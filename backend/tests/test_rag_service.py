"""AFT-022: grounded RAG orchestration. Offline.

Real retrieval models, the real AFT-021 assembler, the real AFT-020 builder,
MockProvider and ClaudeProvider over an ``httpx2.MockTransport``. The
retriever is a fake that returns real ``RetrievalResponse`` objects. No
database, embedding model, network, credentials or paid calls.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import Any
from xml.sax.saxutils import escape

import httpx2
import pytest
from test_claude_provider import (
    Transport,
    client_for,
    message_json,
    ok,
    raising,
    status,
)
from test_context_assembly import TIMINGS, chunk_fields, collection

from backend.context import (
    SEPARATOR,
    ConflictingDuplicateError,
    InvalidContextBudgetError,
    InvalidRetrievalInputError,
    SourceMetadataMismatchError,
    assemble_context,
)
from backend.context.assembly import _from_retrieved
from backend.llm import (
    ClaudeProvider,
    GenerationRequest,
    GenerationResponse,
    MockProvider,
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    TokenUsage,
)
from backend.prompts import (
    DEFAULT_PROMPT_REGISTRY,
    GROUNDED_ANSWER,
    PromptIdentity,
    PromptRegistry,
    PromptTemplate,
    PromptVariableError,
    PromptVersionError,
    build_generation_request,
)
from backend.rag import (
    CONTEXT_BUDGET_EXHAUSTED_ANSWER,
    INSUFFICIENT_EVIDENCE_ANSWER,
    NOT_GENERATED,
    InvalidRagOptionsError,
    RagOptions,
    RagResult,
    RagService,
    RagTimings,
)
from backend.rag.models import classify
from backend.retrieval import (
    HybridChunk,
    HybridRequest,
    HybridResponse,
    IncompatibleEmbeddingSpaceError,
    InvalidRetrievalRequestError,
    LexicalIndexError,
    RetrievalDatabaseError,
    RetrievalRequest,
    RetrievalResponse,
    RetrievedChunk,
)

FP = "a" * 64
OTHER_FP = "b" * 64
QUESTION = "QUESTION-SENTINEL-61: how many exercises are in the drill?"
EVIDENCE = "EVIDENCE-SENTINEL-62"
ANSWER = "ANSWER-SENTINEL-63"
SENSITIVE = (QUESTION, EVIDENCE, ANSWER)
OPTIONS = RagOptions(max_context_chars=8_000, max_output_tokens=256)  # illustrative


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    for name in ("ANTHROPIC_CUSTOM_HEADERS", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------- helpers


def chunk(n: int, **overrides: Any) -> RetrievedChunk:
    overrides.setdefault("text", f"{EVIDENCE} {n}.")
    return RetrievedChunk(
        rank=n,
        distance=0.2 + n / 100,
        similarity=0.8 - n / 100,
        space_fingerprint=FP,
        **chunk_fields(n, **overrides),
    )


def response(*results: Any, **coll: Any) -> RetrievalResponse:
    coll.setdefault("space_fingerprint", FP)
    return RetrievalResponse(collection(**coll), tuple(results), TIMINGS)


def question(**fields: Any) -> RetrievalRequest:
    fields.setdefault("top_k", 5)
    return RetrievalRequest(QUESTION, 47, FP, **fields)


class FakeRetriever:
    """Returns a canned response (or raises) and records the order of events.
    It "owns" a resource that is released before ``search`` returns, like
    SemanticRetriever's owned connection."""

    def __init__(self, result: Any, events: list[str] | None = None) -> None:
        self.result = result
        self.events = events if events is not None else []
        self.requests: list[RetrievalRequest] = []
        self.resource_open = False

    def search(self, request: RetrievalRequest) -> Any:
        self.requests.append(request)
        self.resource_open = True
        try:
            self.events.append("search")
            if isinstance(self.result, BaseException):
                raise self.result
            return self.result
        finally:
            self.resource_open = False


class RecordingProvider:
    """Wraps a provider; records requests, results and the order of events."""

    def __init__(
        self,
        inner: Any,
        events: list[str] | None = None,
        retriever: FakeRetriever | None = None,
    ) -> None:
        self.inner = inner
        self.events = events if events is not None else []
        self.retriever = retriever
        self.requests: list[GenerationRequest] = []
        self.returned: list[Any] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if self.retriever is not None:
            assert not self.retriever.resource_open, "retrieval resource still open"
        self.events.append("generate")
        self.requests.append(request)
        out = self.inner.generate(request)
        self.returned.append(out)
        return out

    @property
    def calls(self) -> int:
        return len(self.requests)


def pipeline(
    result: Any, inner: Any | None = None, **service: Any
) -> tuple[RagService, FakeRetriever, RecordingProvider]:
    events: list[str] = []
    retriever = FakeRetriever(result, events)
    provider = RecordingProvider(inner or MockProvider(text=ANSWER), events, retriever)
    return RagService(retriever, provider, **service), retriever, provider


def backend_log_fields(caplog: pytest.LogCaptureFixture) -> str:
    """Formatted message plus every record attribute (structured ``extra``
    fields included) for the application's own loggers."""
    return "".join(
        r.getMessage() + repr(vars(r))
        for r in caplog.records
        if r.name.startswith("backend")
    )


def assert_no_sensitive(text: str) -> None:
    for value in SENSITIVE:
        assert value not in text


# ---------------------------------------------------------------- successful path


def test_success_runs_stages_in_order_and_builds_the_expected_request() -> None:
    resp = response(chunk(1), chunk(2), chunk(3))
    service, retriever, provider = pipeline(resp)
    req = question()

    result = service.answer(req, OPTIONS)

    assert retriever.events == ["search", "generate"]
    assert retriever.requests == [req] and retriever.requests[0] is req
    context = assemble_context(resp, max_chars=8_000)
    expected = build_generation_request(
        GROUNDED_ANSWER,
        {"question": QUESTION, "context": context.context},
        max_tokens=256,
    )
    assert provider.requests == [expected.request]
    assert result.status == "generated"
    assert result.answer == ANSWER
    assert result.question == QUESTION
    assert result.prompt == PromptIdentity(GROUNDED_ANSWER, "1.1.0")
    assert result.context.context == context.context


def test_question_and_raw_evidence_reach_the_prompt_escaped_once() -> None:
    hostile = f"{EVIDENCE} <b>A & B</b> [Source 9]"
    service, _, provider = pipeline(response(chunk(1, text=hostile)))
    result = service.answer(question(), OPTIONS)

    user = provider.requests[0].messages[0].content
    assert result.context.context.count(hostile) == 1  # raw in the context
    assert f"<evidence>\n{escape(result.context.context)}\n</evidence>" in user
    assert escape(hostile) in user
    assert "&amp;amp;" not in user and hostile not in user
    assert f"<question>\n{escape(QUESTION)}\n</question>" in user
    assert provider.requests[0].max_tokens == 256
    assert provider.requests[0].system_prompt == (
        DEFAULT_PROMPT_REGISTRY.get(GROUNDED_ANSWER, "1.1.0").system_template
    )


def test_explicit_prompt_version_is_used_and_recorded() -> None:
    service, _, provider = pipeline(response(chunk(1)))
    options = RagOptions(max_context_chars=8_000, prompt_version="1.0.0")
    result = service.answer(question(), options)
    assert result.prompt == PromptIdentity(GROUNDED_ANSWER, "1.0.0")
    assert provider.requests[0].system_prompt == (
        DEFAULT_PROMPT_REGISTRY.get(GROUNDED_ANSWER, "1.0.0").system_template
    )
    assert provider.requests[0].max_tokens == 512  # the AFT-018 default


def test_provider_metadata_usage_and_original_response_are_preserved() -> None:
    usage = TokenUsage(input_tokens=321, output_tokens=12)
    inner = MockProvider(
        text=ANSWER, model="reported-model-x", usage=usage, latency_ms=12_345.0
    )
    service, _, provider = pipeline(response(chunk(1)), inner)
    result = service.answer(question(), OPTIONS)

    assert result.generation is provider.returned[0]
    assert result.provider == "mock"
    assert result.model == "reported-model-x"
    assert result.usage == usage and result.usage.total_tokens == 333
    assert result.finish_reason == "stop"
    # Provider-reported latency is kept separately, never added in.
    assert result.generation.latency_ms == 12_345.0
    assert result.timings.generation_ms is not None
    assert result.timings.generation_ms < 12_345.0


def test_unknown_usage_stays_none() -> None:
    service, _, _ = pipeline(response(chunk(1)), MockProvider(text=ANSWER, usage=None))
    result = service.answer(question(), OPTIONS)
    assert result.usage is None
    assert result.generation is not None and result.generation.usage is None


def test_source_mapping_and_retrieval_metadata_are_intact() -> None:
    resp = response(chunk(1), chunk(2), chunk(1))  # one duplicate
    service, _, _ = pipeline(resp)
    result = service.answer(question(), OPTIONS)

    assert result.retrieval is resp
    assert result.collection is resp.collection
    assert result.context.collection is resp.collection
    assert result.collection.space_fingerprint == FP
    assert result.context.input_chunks == 3
    assert result.context.duplicates_removed == 1
    assert [s.source_id for s in result.sources] == [1, 2]
    for source, original in zip(result.sources, resp.results, strict=False):
        assert source.result is original
        assert source.rank == original.rank
        assert source.result.similarity == original.similarity
        assert source.document_id == resp.collection.document_id
        assert source.edition_id == resp.collection.edition_id


def test_timings_are_finite_and_non_negative() -> None:
    service, _, _ = pipeline(response(chunk(1)))
    t = service.answer(question(), OPTIONS).timings
    stages = (t.retrieval_ms, t.assembly_ms, t.prompt_ms, t.generation_ms)
    for value in (*stages, t.total_ms):
        assert value is not None and math.isfinite(value) and value >= 0
    assert t.total_ms >= sum(v for v in stages if v is not None) - 1e-6


def test_mock_and_claude_providers_share_the_same_path() -> None:
    def application(service: RagService) -> RagResult:
        return service.answer(question(), OPTIONS)

    body = message_json(content=[{"type": "text", "text": ANSWER}])
    transport = Transport(ok(body))
    claude = ClaudeProvider(client_for(transport))
    for provider, expected in ((MockProvider(text=ANSWER), "mock"), (claude, "claude")):
        result = application(RagService(FakeRetriever(response(chunk(1))), provider))
        assert result.status == "generated"
        assert result.answer == ANSWER
        assert result.provider == expected

    assert len(transport.requests) == 1
    sent = transport.bodies[0]
    assert sent["max_tokens"] == 256
    content = sent["messages"][0]["content"]
    assert escape(f"{EVIDENCE} 1.") in content and "&amp;amp;" not in content
    assert "temperature" not in sent


# ---------------------------------------------------------------- abstention


def assert_not_generated(result: RagResult, status: str, answer: str) -> None:
    assert result.status == status and status in NOT_GENERATED
    assert result.answer == answer
    assert result.sources == ()
    assert result.context.is_empty and result.context.context == ""
    assert result.prompt is None and result.generation is None
    assert not result.generation_attempted
    assert result.provider is None and result.model is None
    assert result.usage is None and result.finish_reason is None
    assert result.timings.prompt_ms is None
    assert result.timings.generation_ms is None
    assert not result.timings.generation_attempted


def test_abstains_when_retrieval_returns_nothing() -> None:
    resp = response()
    service, retriever, provider = pipeline(resp)
    result = service.answer(question(), OPTIONS)

    assert_not_generated(result, "insufficient_evidence", INSUFFICIENT_EVIDENCE_ANSWER)
    assert provider.calls == 0 and retriever.events == ["search"]
    assert result.retrieval is resp
    assert result.context.input_chunks == 0 == result.context.unique_chunks


def test_budget_exhaustion_is_not_reported_as_missing_evidence() -> None:
    resp = response(chunk(1), chunk(2), chunk(3), chunk(1))  # one duplicate
    service, retriever, provider = pipeline(resp)
    result = service.answer(question(), RagOptions(max_context_chars=10))

    assert_not_generated(
        result, "context_budget_exhausted", CONTEXT_BUDGET_EXHAUSTED_ANSWER
    )
    assert result.answer != INSUFFICIENT_EVIDENCE_ANSWER
    assert provider.calls == 0 and retriever.events == ["search"]  # no retry
    assert result.retrieval is resp and len(result.retrieval.results) == 4
    assert result.context.input_chunks == 4
    assert result.context.duplicates_removed == 1
    assert result.context.unique_chunks == 3
    assert result.context.included_chunks == 0
    assert result.context.excluded_chunks == 3
    assert result.context.max_chars == 10  # the budget was not raised
    assert result.timings.retrieval_ms >= 0 and result.timings.assembly_ms >= 0


def test_partial_budget_still_generates() -> None:
    full = assemble_context(response(chunk(1), chunk(2)), max_chars=8_000)
    budget = len(full.context.split(SEPARATOR + "[Source 2]\n")[0])  # first block only
    service, _, provider = pipeline(response(chunk(1), chunk(2)))
    result = service.answer(question(), RagOptions(max_context_chars=budget))
    assert result.status == "generated" and provider.calls == 1
    assert result.context.included_chunks == 1 and result.context.excluded_chunks == 1


# ---------------------------------------------------------------- validation


def test_blank_question_is_rejected_by_the_existing_request_model() -> None:
    for bad in ("", "   \n\t"):
        with pytest.raises(InvalidRetrievalRequestError):
            RetrievalRequest(bad, 47, FP)


@pytest.mark.parametrize("bad", [0, -1, True, False, 1.5, "8000", None])
def test_invalid_character_budget(bad: Any) -> None:
    with pytest.raises(InvalidContextBudgetError):
        RagOptions(max_context_chars=bad)


@pytest.mark.parametrize("bad", [0, -5, True, False, 2.0, "256", None])
def test_invalid_output_token_limit(bad: Any) -> None:
    with pytest.raises(InvalidRagOptionsError) as info:
        RagOptions(max_context_chars=100, max_output_tokens=bad)
    assert isinstance(info.value, ValueError)


@pytest.mark.parametrize("bad", ["9.9.9", "", "  ", "1.1", 1])
def test_unknown_or_invalid_prompt_version_fails_before_retrieval(bad: Any) -> None:
    service, retriever, provider = pipeline(response(chunk(1)))
    with pytest.raises(PromptVersionError):
        service.answer(
            question(), RagOptions(max_context_chars=100, prompt_version=bad)
        )
    assert retriever.requests == [] and provider.calls == 0


def test_wrong_argument_types() -> None:
    service, retriever, provider = pipeline(response(chunk(1)))
    with pytest.raises(TypeError):
        service.answer(QUESTION, OPTIONS)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        service.answer(question(), {"max_context_chars": 1})  # type: ignore[arg-type]
    assert retriever.requests == [] and provider.calls == 0


def test_constructor_requires_injected_components() -> None:
    retriever, provider = FakeRetriever(response()), MockProvider()
    with pytest.raises(TypeError):
        RagService(object(), provider)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        RagService(retriever, object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        RagService(retriever, provider, registry={})  # type: ignore[arg-type]


def test_embedding_space_mismatch() -> None:
    service, _, provider = pipeline(response(chunk(1), space_fingerprint=OTHER_FP))
    with pytest.raises(IncompatibleEmbeddingSpaceError):
        service.answer(question(), OPTIONS)
    assert provider.calls == 0


def test_result_from_another_embedding_space_is_rejected_by_the_assembler() -> None:
    other = dataclasses.replace(chunk(1), space_fingerprint=OTHER_FP)
    service, _, provider = pipeline(response(other))
    with pytest.raises(SourceMetadataMismatchError, match="embedding space"):
        service.answer(question(), OPTIONS)
    assert provider.calls == 0


@pytest.mark.parametrize(
    ("resp", "req", "message"),
    [
        (None, {}, "RetrievalResponse"),
        ("not a response", {}, "RetrievalResponse"),
        (
            HybridResponse(collection(space_fingerprint=FP), (), TIMINGS, 0, 0),
            {},
            "RetrievalResponse",
        ),
        (RetrievalResponse(None, (), TIMINGS), {}, "collection"),  # type: ignore[arg-type]
        (response(chunk(1), chunk_set_id=48), {}, "chunk set"),
        (RetrievalResponse(collection(space_fingerprint=FP), [], TIMINGS), {}, "tuple"),  # type: ignore[arg-type]
        (response(chunk(1), chunk(2)), {"top_k": 1}, "top_k"),
        (response(chunk(1)), {"chapter": 4}, "chapter"),
        (response(chunk(1, chapter=None)), {"chapter": 5}, "chapter"),
        (response(chunk(1)), {"content_class": "exercise"}, "content class"),
        (response(chunk(1), "junk"), {}, "result 2"),
    ],
)
def test_invalid_or_mismatched_retrieval_response(
    resp: Any, req: dict[str, Any], message: str
) -> None:
    service, _, provider = pipeline(resp)
    with pytest.raises(InvalidRetrievalInputError, match=message):
        service.answer(question(**req), OPTIONS)
    assert provider.calls == 0


def hybrid_question(**fields: Any) -> HybridRequest:
    return HybridRequest(QUESTION, 47, FP, **{"top_k": 5, **fields})


def hybrid_response(*sources: RetrievedChunk) -> HybridResponse:
    """The sources in this order, the first found by BM25 only."""
    results = tuple(
        HybridChunk(
            rank=rank,
            rrf_score=1 / (60 + rank),
            semantic_rank=None if rank == 1 else rank,
            semantic_similarity=None if rank == 1 else 0.5,
            lexical_rank=rank,
            lexical_score=2.0,
            source=_from_retrieved(source),
        )
        for rank, source in enumerate(sources, start=1)
    )
    return HybridResponse(
        collection(space_fingerprint=FP), results, TIMINGS, 1, len(results), "bm25"
    )


def test_a_hybrid_request_uses_the_same_pipeline() -> None:
    hybrid, _, _ = pipeline(hybrid_response(chunk(1), chunk(2)))
    semantic, _, _ = pipeline(response(chunk(1), chunk(2)))
    one = hybrid.answer(hybrid_question(), OPTIONS)
    two = semantic.answer(question(), OPTIONS)
    assert one.status == "generated"
    # Same chunks in the same order: same evidence, prompt and provenance.
    assert one.context.context == two.context.context
    assert one.prompt == two.prompt
    assert [s.chunk for s in one.sources] == [s.chunk for s in two.sources]
    assert isinstance(one.retrieval, HybridResponse)
    assert one.sources[0].result.semantic_rank is None


@pytest.mark.parametrize(
    ("resp", "req", "message"),
    [
        (response(chunk(1)), {}, "HybridResponse"),
        (hybrid_response(chunk(1), chunk(2)), {"top_k": 1}, "top_k"),
        (hybrid_response(chunk(1)), {"chapter": 4}, "chapter"),
        (hybrid_response(chunk(1)), {"content_class": "exercise"}, "content class"),
    ],
)
def test_a_mismatched_hybrid_response_is_rejected(
    resp: Any, req: dict[str, Any], message: str
) -> None:
    service, _, provider = pipeline(resp)
    with pytest.raises(InvalidRetrievalInputError, match=message):
        service.answer(hybrid_question(**req), OPTIONS)
    assert provider.calls == 0


def test_a_stale_index_is_an_error_not_an_abstention() -> None:
    service, _, provider = pipeline(LexicalIndexError("stale"))
    with pytest.raises(LexicalIndexError):
        service.answer(hybrid_question(), OPTIONS)
    assert provider.calls == 0


def test_matching_filters_are_accepted() -> None:
    service, _, _ = pipeline(response(chunk(1, content_class="exercise")))
    result = service.answer(question(chapter=5, content_class="exercise"), OPTIONS)
    assert result.status == "generated"


# ---------------------------------------------------------------- failures


def test_retrieval_failure_propagates_without_generation() -> None:
    error = RetrievalDatabaseError("database query failed")
    service, _, provider = pipeline(error)
    with pytest.raises(RetrievalDatabaseError) as info:
        service.answer(question(), OPTIONS)
    assert info.value is error and provider.calls == 0


@pytest.mark.parametrize(
    ("results", "error"),
    [
        ((chunk(1, document_id="doc-other"),), SourceMetadataMismatchError),
        ((chunk(1), chunk(1, text="different")), ConflictingDuplicateError),
    ],
)
def test_context_assembly_failure_propagates_without_generation(
    results: tuple[Any, ...], error: type[Exception]
) -> None:
    service, _, provider = pipeline(response(*results))
    with pytest.raises(error):
        service.answer(question(), OPTIONS)
    assert provider.calls == 0


def custom_template(
    version: str, system: str, user: str | None = None
) -> PromptTemplate:
    return PromptTemplate(
        name=GROUNDED_ANSWER,
        version=version,
        system_template=system,
        user_template=user or "<evidence>\n$context\n</evidence>\n<q>$question</q>",
    )


def test_prompt_construction_failure_propagates_without_generation() -> None:
    registry = PromptRegistry(
        [custom_template("2.0.0", "System.", "$context $question $extra")],
        {GROUNDED_ANSWER: "2.0.0"},
    )
    service, retriever, provider = pipeline(response(chunk(1)), registry=registry)
    with pytest.raises(PromptVariableError):
        service.answer(question(), OPTIONS)
    assert len(retriever.requests) == 1 and provider.calls == 0


@pytest.mark.parametrize(
    "error",
    [
        ProviderTimeoutError("timed out", provider="mock"),
        ProviderRateLimitError("rate limited", provider="mock"),
        ProviderAuthenticationError("authentication failed", provider="mock"),
        ProviderResponseError("malformed response", provider="mock"),
    ],
)
def test_provider_errors_propagate_unchanged_without_retry(
    error: ProviderError,
) -> None:
    service, _, provider = pipeline(response(chunk(1)), MockProvider(error=error))
    with pytest.raises(ProviderError) as info:
        service.answer(question(), OPTIONS)
    assert info.value is error
    assert provider.calls == 1  # no retry, no fallback


def test_provider_returning_a_non_response_is_malformed() -> None:
    class Broken:
        def generate(self, request: GenerationRequest) -> Any:
            return {"text": ANSWER}

    service = RagService(FakeRetriever(response(chunk(1))), Broken())
    with pytest.raises(ProviderResponseError) as info:
        service.answer(question(), OPTIONS)
    assert ANSWER not in str(info.value)


@pytest.mark.parametrize("text", ["", "   ", " \n\t\n "])
def test_empty_output_is_explicit(text: str) -> None:
    service, _, _ = pipeline(response(chunk(1)), MockProvider(text=text))
    result = service.answer(question(), OPTIONS)
    assert result.status == "empty_output"
    assert result.answer == ""
    assert result.generation is not None and result.generation.text == text
    assert result.answer != INSUFFICIENT_EVIDENCE_ANSWER
    assert result.sources  # evidence existed; this is not abstention


@pytest.mark.parametrize(
    ("finish", "text"),
    [("length", "Partial ans"), ("length", ""), ("other", "Refused."), ("other", "")],
)
def test_early_stop_is_incomplete_not_a_completed_answer(
    finish: Any, text: str
) -> None:
    inner = MockProvider(text=text, finish_reason=finish)
    service, _, _ = pipeline(response(chunk(1)), inner)
    result = service.answer(question(), OPTIONS)
    assert result.status == "incomplete"
    assert result.answer == text
    assert result.finish_reason == finish


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (status(429, "rate_limit_error"), ProviderRateLimitError),
        (status(401, "authentication_error"), ProviderAuthenticationError),
        (raising(httpx2.ReadTimeout), ProviderTimeoutError),
        (
            ok(message_json(stop_reason=None)),
            ProviderResponseError,
        ),
    ],
)
def test_claude_failures_stay_distinguishable(
    reply: Any, error: type[ProviderError], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    transport = Transport(reply)
    service = RagService(
        FakeRetriever(response(chunk(1))), ClaudeProvider(client_for(transport))
    )
    with pytest.raises(error) as info:
        service.answer(question(), OPTIONS)
    assert len(transport.requests) == 1  # no retry
    # Our loggers only: the Anthropic SDK's own DEBUG logging includes request
    # bodies (documented; keep that logger above DEBUG in production).
    assert_no_sensitive(str(info.value) + repr(info.value) + backend_log_fields(caplog))


def test_claude_max_tokens_stop_is_incomplete() -> None:
    body = message_json(
        content=[{"type": "text", "text": "Partial"}], stop_reason="max_tokens"
    )
    service = RagService(
        FakeRetriever(response(chunk(1))),
        ClaudeProvider(client_for(Transport(ok(body)))),
    )
    result = service.answer(question(), OPTIONS)
    assert result.status == "incomplete" and result.finish_reason == "length"
    assert result.answer == "Partial"


# ---------------------------------------------------------------- registry


def test_custom_registry_is_used_for_resolution_and_rendering() -> None:
    registry = PromptRegistry(
        [
            custom_template("1.1.0", "CUSTOM 1.1.0 SYSTEM."),
            custom_template("3.0.0", "CUSTOM 3.0.0 SYSTEM."),
        ],
        {GROUNDED_ANSWER: "3.0.0"},
    )
    service, _, provider = pipeline(response(chunk(1)), registry=registry)

    default = service.answer(question(), OPTIONS)
    assert default.prompt == PromptIdentity(GROUNDED_ANSWER, "3.0.0")
    assert provider.requests[-1].system_prompt == "CUSTOM 3.0.0 SYSTEM."

    # Same version number as the default registry's, rendered from the custom one.
    explicit = service.answer(
        question(), RagOptions(max_context_chars=8_000, prompt_version="1.1.0")
    )
    assert explicit.prompt == PromptIdentity(GROUNDED_ANSWER, "1.1.0")
    assert provider.requests[-1].system_prompt == "CUSTOM 1.1.0 SYSTEM."


def test_version_only_in_the_default_registry_is_rejected() -> None:
    registry = PromptRegistry(
        [custom_template("3.0.0", "CUSTOM.")], {GROUNDED_ANSWER: "3.0.0"}
    )
    service, retriever, provider = pipeline(response(chunk(1)), registry=registry)
    with pytest.raises(PromptVersionError):
        service.answer(
            question(), RagOptions(max_context_chars=100, prompt_version="1.0.0")
        )
    assert retriever.requests == [] and provider.calls == 0


# ---------------------------------------------------------------- invariants


def generated_result(**overrides: Any) -> dict[str, Any]:
    resp = response(chunk(1))
    generation = MockProvider(text=ANSWER).generate(
        GenerationRequest(messages=[{"role": "user", "content": "q"}])
    )
    values: dict[str, Any] = {
        "question": QUESTION,
        "status": "generated",
        "answer": ANSWER,
        "retrieval": resp,
        "context": assemble_context(resp, max_chars=8_000),
        "prompt": PromptIdentity(GROUNDED_ANSWER, "1.1.0"),
        "generation": generation,
        "timings": RagTimings(1.0, 1.0, 1.0, 1.0, 5.0),
    }
    values.update(overrides)
    return values


def abstained_result(**overrides: Any) -> dict[str, Any]:
    resp = response()
    values: dict[str, Any] = {
        "question": QUESTION,
        "status": "insufficient_evidence",
        "answer": INSUFFICIENT_EVIDENCE_ANSWER,
        "retrieval": resp,
        "context": assemble_context(resp, max_chars=8_000),
        "prompt": None,
        "generation": None,
        "timings": RagTimings(1.0, 1.0, None, None, 2.0),
    }
    values.update(overrides)
    return values


def test_valid_results_construct() -> None:
    RagResult(**generated_result())
    RagResult(**abstained_result())


@pytest.mark.parametrize(
    "overrides",
    [
        {"question": "  "},
        {"question": None},
        {"status": "answered"},
        {"answer": "something else"},
        {"answer": None},
        {"prompt": None},
        {"prompt": PromptIdentity("query_rewriting", "1.0.0")},
        {"generation": None},
        {"timings": RagTimings(1.0, 1.0, None, None, 2.0)},
        {"status": "empty_output", "answer": ""},
        {"status": "incomplete"},
        {"status": "insufficient_evidence", "answer": INSUFFICIENT_EVIDENCE_ANSWER},
        {"retrieval": response(chunk(1))},  # a different collection object
        {"retrieval": "x"},
        {"context": "x"},
        {"timings": "x"},
    ],
)
def test_inconsistent_generated_results_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="inconsistent"):
        RagResult(**generated_result(**overrides))


def test_empty_output_permits_an_empty_answer_only() -> None:
    generation = MockProvider(text="  \n").generate(
        GenerationRequest(messages=[{"role": "user", "content": "q"}])
    )
    RagResult(
        **generated_result(status="empty_output", answer="", generation=generation)
    )
    with pytest.raises(ValueError, match="inconsistent"):
        RagResult(
            **generated_result(
                status="empty_output", answer="  \n", generation=generation
            )
        )
    with pytest.raises(ValueError, match="inconsistent"):
        RagResult(
            **generated_result(status="generated", answer="", generation=generation)
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"answer": "made up"},
        {"prompt": PromptIdentity(GROUNDED_ANSWER, "1.1.0")},
        {"status": "generated"},
        {"timings": RagTimings(1.0, 1.0, 1.0, 1.0, 5.0)},
    ],
)
def test_inconsistent_abstentions_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="inconsistent"):
        RagResult(**abstained_result(**overrides))


def exhausted_result(**overrides: Any) -> dict[str, Any]:
    resp = response(chunk(1), chunk(2))
    values = abstained_result(
        status="context_budget_exhausted",
        answer=CONTEXT_BUDGET_EXHAUSTED_ANSWER,
        retrieval=resp,
        context=assemble_context(resp, max_chars=10),
    )
    values.update(overrides)
    return values


def test_valid_budget_exhausted_result_constructs() -> None:
    result = RagResult(**exhausted_result())
    assert result.sources == () and result.context.unique_chunks == 2


def test_insufficient_evidence_requires_empty_retrieval() -> None:
    # Chunks were retrieved and all excluded: that is budget exhaustion.
    with pytest.raises(ValueError, match="inconsistent"):
        RagResult(**exhausted_result(status="insufficient_evidence"))
    with pytest.raises(ValueError, match="inconsistent"):
        RagResult(
            **exhausted_result(
                status="insufficient_evidence", answer=INSUFFICIENT_EVIDENCE_ANSWER
            )
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"answer": INSUFFICIENT_EVIDENCE_ANSWER},
        {"answer": "made up"},
        {"prompt": PromptIdentity(GROUNDED_ANSWER, "1.1.0")},
        {"timings": RagTimings(1.0, 1.0, 1.0, 1.0, 5.0)},
        {"status": "generated"},
    ],
)
def test_inconsistent_budget_exhaustion_is_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="inconsistent"):
        RagResult(**exhausted_result(**overrides))


def test_budget_exhaustion_requires_retrieved_and_fully_excluded_chunks() -> None:
    empty = response()
    with pytest.raises(ValueError, match="inconsistent"):  # nothing was retrieved
        RagResult(
            **exhausted_result(
                retrieval=empty, context=assemble_context(empty, max_chars=10)
            )
        )
    fits = response(chunk(1))
    with pytest.raises(ValueError, match="inconsistent"):  # evidence was included
        RagResult(
            **exhausted_result(
                retrieval=fits, context=assemble_context(fits, max_chars=8_000)
            )
        )


def test_abstention_requires_empty_context() -> None:
    resp = response(chunk(1))
    with pytest.raises(ValueError, match="inconsistent"):
        RagResult(
            **abstained_result(
                retrieval=resp, context=assemble_context(resp, max_chars=8_000)
            )
        )


@pytest.mark.parametrize(
    "values",
    [
        (math.nan, 1.0, None, None, 1.0),
        (1.0, math.inf, None, None, 1.0),
        (1.0, 1.0, None, None, -1.0),
        (True, 1.0, None, None, 1.0),
        ("1", 1.0, None, None, 1.0),
        (1.0, 1.0, -0.5, 1.0, 1.0),
        (1.0, 1.0, 1.0, None, 1.0),
        (1.0, 1.0, None, 1.0, 1.0),
    ],
)
def test_invalid_timings(values: tuple[Any, ...]) -> None:
    with pytest.raises(ValueError, match="timings"):
        RagTimings(*values)


def test_classify() -> None:
    def gen(text: str, finish: Any) -> GenerationResponse:
        return GenerationResponse(
            text=text,
            model="m",
            provider="p",
            usage=None,
            finish_reason=finish,
            latency_ms=0,
        )

    assert classify(gen("x", "stop")) == "generated"
    assert classify(gen(" ", "stop")) == "empty_output"
    assert classify(gen("x", "length")) == "incomplete"
    assert classify(gen("x", "other")) == "incomplete"


def test_results_are_immutable() -> None:
    result = RagResult(**generated_result())
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.answer = "changed"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        OPTIONS.max_context_chars = 1  # type: ignore[misc]


# ---------------------------------------------------------------- privacy


def test_logs_hold_counts_and_ids_only(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    service, _, _ = pipeline(response(chunk(1), chunk(2)))
    service.answer(question(), OPTIONS)
    service.answer(question(), RagOptions(max_context_chars=10))
    pipeline(response())[0].answer(question(), OPTIONS)

    records = [r for r in caplog.records if r.name == "backend.rag.service"]
    assert len(records) == 3
    assert "rag generated: chunk_set=47 results=2 included=2" in records[0].getMessage()
    assert "prompt_version=1.1.0 finish=stop" in records[0].getMessage()
    assert "rag context_budget_exhausted" in records[1].getMessage()
    assert "prompt_version=- finish=-" in records[1].getMessage()
    assert (
        "rag insufficient_evidence: chunk_set=47 results=0" in records[2].getMessage()
    )
    fields = backend_log_fields(caplog)
    assert "mock" not in fields  # provider and model are never logged
    assert_no_sensitive(caplog.text + fields)


@pytest.mark.parametrize(
    "identifier",
    [
        "acct-7731.internal-deployment/CONFIDENTIAL-MODEL-SENTINEL-64",  # safe chars only
        "model\nFORGED LOG LINE",  # log injection
    ],
)
def test_provider_identifiers_are_never_logged(
    identifier: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    service, _, _ = pipeline(
        response(chunk(1)), MockProvider(text=ANSWER, model=identifier)
    )
    result = service.answer(question(), OPTIONS)
    assert result.model == identifier  # preserved in the result
    assert result.generation is not None and result.generation.model == identifier
    ours = backend_log_fields(caplog)
    assert "SENTINEL-64" not in ours and "FORGED" not in ours
    assert "rag generated:" in ours


def test_provider_name_is_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    class Named:
        def generate(self, request: GenerationRequest) -> GenerationResponse:
            return GenerationResponse(
                text=ANSWER,
                model="m",
                provider="tenant-PROVIDER-SENTINEL-65",
                usage=None,
                finish_reason="stop",
                latency_ms=0.0,
            )

    caplog.set_level(logging.DEBUG)
    result = RagService(FakeRetriever(response(chunk(1))), Named()).answer(
        question(), OPTIONS
    )
    assert result.provider == "tenant-PROVIDER-SENTINEL-65"
    assert "SENTINEL-65" not in caplog.text + backend_log_fields(caplog)


CONFIDENTIAL_MODEL = "acct-7731.internal-deployment/CONFIDENTIAL-MODEL-SENTINEL-68"


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (message_json(model=CONFIDENTIAL_MODEL), None),
        (
            message_json(model=CONFIDENTIAL_MODEL, stop_reason=None),
            ProviderResponseError,
        ),
    ],
    ids=["success", "malformed-response"],
)
def test_claude_confidential_model_is_absent_from_all_log_fields(
    body: dict[str, Any],
    error: type[Exception] | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="backend")
    service = RagService(
        FakeRetriever(response(chunk(1))),
        ClaudeProvider(client_for(Transport(ok(body)))),
    )
    if error is None:
        result = service.answer(question(), OPTIONS)
        assert result.model == CONFIDENTIAL_MODEL  # preserved in the result
        assert result.generation is not None
        assert result.generation.model == CONFIDENTIAL_MODEL
    else:
        with pytest.raises(error):
            service.answer(question(), OPTIONS)
    fields = backend_log_fields(caplog)
    assert "SENTINEL-68" not in fields
    assert_no_sensitive(fields)


def test_claude_failure_record_has_no_model_field(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="backend")
    provider = ClaudeProvider(client_for(Transport(status(429, "rate_limit_error"))))
    # Simulates a confidential configured deployment id (test only).
    provider._model = CONFIDENTIAL_MODEL  # type: ignore[attr-defined]
    service = RagService(FakeRetriever(response(chunk(1))), provider)
    with pytest.raises(ProviderRateLimitError):
        service.answer(question(), OPTIONS)
    (record,) = [r for r in caplog.records if r.name == "backend.llm.claude"]
    assert record.getMessage() == "claude generation failed"
    assert not hasattr(record, "model")
    assert "SENTINEL-68" not in backend_log_fields(caplog)


def test_unexpected_prompt_version_is_not_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    odd = RagResult(
        **generated_result(prompt=PromptIdentity(GROUNDED_ANSWER, "x-SENTINEL-66"))
    )
    RagService._log(odd)
    assert "SENTINEL-66" not in caplog.text + backend_log_fields(caplog)
    assert "prompt_version=<invalid>" in caplog.text


def test_error_messages_do_not_echo_content() -> None:
    cases = [
        (response(chunk(1), space_fingerprint=OTHER_FP), {}),
        (response(chunk(1), chunk_set_id=48), {}),
        (response(chunk(1)), {"chapter": 4}),
    ]
    for resp, req in cases:
        service, _, _ = pipeline(resp)
        with pytest.raises(Exception) as info:
            service.answer(question(**req), OPTIONS)
        assert_no_sensitive(str(info.value) + repr(info.value))
        assert info.value.__cause__ is None
