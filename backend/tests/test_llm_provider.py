"""AFT-018: provider-independent LLM interface. Offline: no network, no models."""

from __future__ import annotations

import json
import math
from collections.abc import Callable

import pytest
from pydantic import ValidationError

from backend.llm import (
    DEFAULT_MAX_TOKENS,
    ChatMessage,
    GenerationRequest,
    GenerationResponse,
    LLMProvider,
    MockProvider,
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    TokenUsage,
)

SECRET = "SENSITIVE-PROMPT-7f3a"


def user(content: str = "What is the AFT?") -> ChatMessage:
    return ChatMessage(role="user", content=content)


def request(**overrides: object) -> GenerationRequest:
    fields: dict[str, object] = {"messages": (user(),)}
    fields.update(overrides)
    return GenerationRequest(**fields)  # type: ignore[arg-type]


def response(**overrides: object) -> GenerationResponse:
    fields: dict[str, object] = {
        "text": "Answer.",
        "model": "test-model",
        "provider": "test",
        "usage": TokenUsage(input_tokens=1, output_tokens=2),
        "finish_reason": "stop",
        "latency_ms": 1.5,
    }
    fields.update(overrides)
    return GenerationResponse(**fields)  # type: ignore[arg-type]


# --- C1: ChatMessage --------------------------------------------------------


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_message_roles(role: str) -> None:
    assert ChatMessage(role=role, content="hi").role == role  # type: ignore[arg-type]


@pytest.mark.parametrize("role", ["system", "tool", "User", "", None, 1])
def test_message_rejects_invalid_role(role: object) -> None:
    with pytest.raises(ValidationError):
        ChatMessage(role=role, content="hi")  # type: ignore[arg-type]


@pytest.mark.parametrize("content", ["", " ", "\n\t  \n"])
def test_message_rejects_blank_content(content: str) -> None:
    with pytest.raises(ValidationError):
        user(content)


def test_message_preserves_formatting() -> None:
    text = "  Step 1:\n\n- run **fast**\n    indented\n"
    assert user(text).content == text


@pytest.mark.parametrize("content", [None, 5, b"bytes"])
def test_message_rejects_non_string_content(content: object) -> None:
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content=content)  # type: ignore[arg-type]


def test_models_are_frozen() -> None:
    message = user()
    with pytest.raises(ValidationError):
        message.content = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        (ChatMessage, {"role": "user", "content": "hi", "name": "x"}),
        (GenerationRequest, {"messages": (user(),), "top_p": 0.9}),
        (TokenUsage, {"input_tokens": 1, "output_tokens": 1, "cached": 0}),
    ],
)
def test_unknown_fields_rejected(model: type, fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        model(**fields)


def test_response_unknown_field_rejected() -> None:
    with pytest.raises(ValidationError):
        response(raw={"id": "x"})


# --- C1: GenerationRequest --------------------------------------------------


def test_request_defaults() -> None:
    req = request()
    assert req.max_tokens == DEFAULT_MAX_TOKENS == 512
    assert req.temperature == 0.0
    assert req.system_prompt is None


def test_request_keeps_system_prompt_separate() -> None:
    req = request(
        system_prompt="Cite sources.",
        messages=(user(), ChatMessage(role="assistant", content="Ok."), user("More?")),
    )
    assert req.system_prompt == "Cite sources."
    assert [m.role for m in req.messages] == ["user", "assistant", "user"]


VALID_JSON = (
    '{"messages": [{"role": "user", "content": "hi"},'
    ' {"role": "assistant", "content": "Hello."}], "max_tokens": 64}'
)
EXPECTED = (user("hi"), ChatMessage(role="assistant", content="Hello."))


def test_request_accepts_tuple_of_messages() -> None:
    req = GenerationRequest(messages=EXPECTED)
    assert req.messages == EXPECTED and type(req.messages) is tuple


def test_request_accepts_list_and_stores_tuple() -> None:
    req = GenerationRequest(messages=list(EXPECTED))  # type: ignore[arg-type]
    assert req.messages == EXPECTED and type(req.messages) is tuple


@pytest.mark.parametrize(
    "parse",
    [
        lambda: GenerationRequest.model_validate(json.loads(VALID_JSON)),
        lambda: GenerationRequest.model_validate_json(VALID_JSON),
    ],
    ids=["model_validate-json.loads", "model_validate_json"],
)
def test_request_validates_json_input(parse: Callable[[], GenerationRequest]) -> None:
    # json.loads yields a list: the path FastAPI uses for request bodies.
    req = parse()
    assert req.messages == EXPECTED and type(req.messages) is tuple
    assert req.max_tokens == 64


def test_request_list_of_message_dicts() -> None:
    req = GenerationRequest(messages=[{"role": "user", "content": "hi"}])  # type: ignore[list-item]
    assert req.messages == (user("hi"),) and type(req.messages) is tuple


@pytest.mark.parametrize(
    "messages",
    [
        [],
        (),
        [{"role": "system", "content": "hi"}],
        [{"role": "user", "content": "  "}],
        [{"role": "user"}],
        [{"role": "user", "content": "hi", "name": "x"}],
        ["hi"],
        [None],
    ],
    ids=[
        "empty-list",
        "empty-tuple",
        "bad-role",
        "blank",
        "missing",
        "extra",
        "str",
        "none",
    ],
)
def test_request_rejects_invalid_message_lists(messages: object) -> None:
    with pytest.raises(ValidationError):
        GenerationRequest(messages=messages)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "messages",
    [
        {user()},
        frozenset({user()}),
        (m for m in [user()]),
        {"role": "user", "content": "hi"},
        "hi",
        user(),
        None,
    ],
    ids=["set", "frozenset", "generator", "dict", "str", "message", "none"],
)
def test_request_rejects_unsupported_collections(messages: object) -> None:
    with pytest.raises(ValidationError):
        GenerationRequest(messages=messages)  # type: ignore[arg-type]


def test_request_messages_stay_immutable() -> None:
    req = GenerationRequest(messages=[user()])  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        req.messages = (user("changed"),)  # type: ignore[misc]
    assert isinstance(req.messages, tuple)


def test_request_other_fields_remain_strict() -> None:
    # The list allowance is field-level only.
    with pytest.raises(ValidationError):
        GenerationRequest.model_validate(
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": "5"}
        )


def test_request_rejects_empty_messages() -> None:
    with pytest.raises(ValidationError):
        GenerationRequest(messages=())


def test_request_validates_nested_message_dicts() -> None:
    # A nested dict is validated as a ChatMessage, with the same rules.
    req = GenerationRequest(messages=({"role": "user", "content": "hi"},))  # type: ignore[arg-type]
    assert req.messages == (user("hi"),)
    for bad in ({"role": "system", "content": "hi"}, {"role": "user", "content": " "}):
        with pytest.raises(ValidationError):
            GenerationRequest(messages=(bad,))  # type: ignore[arg-type]


@pytest.mark.parametrize("prompt", ["", "   ", 7])
def test_request_rejects_invalid_system_prompt(prompt: object) -> None:
    with pytest.raises(ValidationError):
        request(system_prompt=prompt)


@pytest.mark.parametrize("value", [0, -1, True, False, 1.0, 1.5, "5", None])
def test_request_rejects_invalid_max_tokens(value: object) -> None:
    with pytest.raises(ValidationError):
        request(max_tokens=value)


@pytest.mark.parametrize("value", [0.0, 0.7, 1.0, 0, 1])
def test_request_accepts_temperature(value: float) -> None:
    assert request(temperature=value).temperature == value


@pytest.mark.parametrize(
    "value", [-0.1, 1.01, 2, math.nan, math.inf, -math.inf, True, "0.5", None]
)
def test_request_rejects_invalid_temperature(value: object) -> None:
    with pytest.raises(ValidationError):
        request(temperature=value)


def test_rendered_validation_error_omits_input() -> None:
    with pytest.raises(ValidationError) as exc:
        GenerationRequest(messages=(user(SECRET),), temperature="hot")  # type: ignore[arg-type]
    assert SECRET not in str(exc.value)
    assert "hot" not in str(exc.value)


# --- C1: TokenUsage ---------------------------------------------------------


def test_usage_total_is_derived_and_serialized() -> None:
    usage = TokenUsage(input_tokens=120, output_tokens=30)
    assert usage.total_tokens == 150
    assert usage.model_dump() == {
        "input_tokens": 120,
        "output_tokens": 30,
        "total_tokens": 150,
    }


def test_usage_rejects_supplied_total() -> None:
    with pytest.raises(ValidationError):
        TokenUsage(input_tokens=1, output_tokens=1, total_tokens=99)  # type: ignore[call-arg]


def test_usage_zero_is_allowed() -> None:
    assert TokenUsage(input_tokens=0, output_tokens=0).total_tokens == 0


@pytest.mark.parametrize(
    "fields",
    [
        {"input_tokens": -1, "output_tokens": 0},
        {"input_tokens": 0, "output_tokens": -5},
        {"input_tokens": 1.0, "output_tokens": 0},
        {"input_tokens": True, "output_tokens": 0},
        {"input_tokens": "3", "output_tokens": 0},
    ],
)
def test_usage_rejects_invalid_counts(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        TokenUsage(**fields)  # type: ignore[arg-type]


# --- C1: GenerationResponse -------------------------------------------------


def test_response_valid() -> None:
    resp = response()
    assert resp.usage is not None and resp.usage.total_tokens == 3
    assert resp.finish_reason == "stop"


def test_response_unreported_usage_is_none_not_zero() -> None:
    assert response(usage=None).usage is None


def test_response_allows_empty_text() -> None:
    assert response(text="", finish_reason="length").text == ""


@pytest.mark.parametrize("reason", ["stop", "length", "other"])
def test_response_finish_reasons(reason: str) -> None:
    assert response(finish_reason=reason).finish_reason == reason


@pytest.mark.parametrize("reason", ["end_turn", "max_tokens", "STOP", "", None])
def test_response_rejects_unnormalized_finish_reason(reason: object) -> None:
    with pytest.raises(ValidationError):
        response(finish_reason=reason)


@pytest.mark.parametrize("field", ["model", "provider"])
@pytest.mark.parametrize("value", ["", "  ", None])
def test_response_rejects_blank_identifiers(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        response(**{field: value})


@pytest.mark.parametrize("latency", [-0.001, math.nan, math.inf, -math.inf, True])
def test_response_rejects_invalid_latency(latency: object) -> None:
    with pytest.raises(ValidationError):
        response(latency_ms=latency)


def test_response_requires_usage_field() -> None:
    fields = response().model_dump(exclude={"usage"})
    with pytest.raises(ValidationError):
        GenerationResponse(**fields)


# --- C3: MockProvider -------------------------------------------------------


def test_mock_returns_simulated_response() -> None:
    mock = MockProvider()
    resp = mock.generate(request())
    assert isinstance(resp, GenerationResponse)
    assert resp.provider == "mock"
    assert resp.text == "Simulated response."
    assert resp.usage == TokenUsage(input_tokens=10, output_tokens=5)


def test_mock_is_configurable_and_deterministic() -> None:
    usage = TokenUsage(input_tokens=7, output_tokens=3)
    mock = MockProvider(
        text="Fixed.", usage=usage, model="m", finish_reason="length", latency_ms=2.0
    )
    first, second = mock.generate(request()), mock.generate(request())
    assert first == second
    assert (first.text, first.model, first.finish_reason) == ("Fixed.", "m", "length")
    assert first.usage == usage and first.latency_ms == 2.0


def test_mock_can_report_no_usage() -> None:
    assert MockProvider(usage=None).generate(request()).usage is None


def test_mock_counts_and_records_calls() -> None:
    mock = MockProvider()
    first, second = request(), request(max_tokens=10)
    assert mock.call_count == 0
    mock.generate(first)
    mock.generate(second)
    assert mock.call_count == 2
    assert mock.requests == [first, second]


def test_mock_simulated_failure_is_deterministic() -> None:
    error = ProviderRateLimitError("Rate limit reached.", provider="mock")
    mock = MockProvider(error=error)
    for expected_calls in (1, 2):
        with pytest.raises(ProviderRateLimitError) as exc:
            mock.generate(request())
        assert exc.value is error
        assert mock.call_count == expected_calls


def test_mock_rejects_invalid_configuration() -> None:
    with pytest.raises(ValidationError):
        MockProvider(latency_ms=-1.0)
    with pytest.raises(ValidationError):
        MockProvider(finish_reason="end_turn")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        MockProvider(error=RuntimeError("x"))  # type: ignore[arg-type]


def test_mock_rejects_unvalidated_request() -> None:
    mock = MockProvider()
    with pytest.raises(TypeError):
        mock.generate({"messages": []})  # type: ignore[arg-type]
    assert mock.call_count == 0


# --- C4: exceptions ---------------------------------------------------------

ERRORS = [
    ProviderConfigurationError,
    ProviderAuthenticationError,
    ProviderTimeoutError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderUnavailableError,
]


@pytest.mark.parametrize("error_type", ERRORS)
def test_errors_share_one_base(error_type: type[ProviderError]) -> None:
    assert issubclass(error_type, ProviderError)
    with pytest.raises(ProviderError) as exc:
        raise error_type("Provider request failed.", provider="claude")
    assert exc.value.provider == "claude"
    assert str(exc.value) == "Provider request failed."


def test_error_provider_is_optional() -> None:
    assert ProviderError("failed").provider is None


def test_errors_are_distinct() -> None:
    assert len(set(ERRORS)) == len(ERRORS)
    assert not issubclass(ProviderTimeoutError, ProviderUnavailableError)


# --- C5: substitution and dependency injection -----------------------------


def answer(provider: LLMProvider, question: str) -> GenerationResponse:
    """A stand-in for application code: depends only on the Protocol."""
    req = GenerationRequest(
        system_prompt="Answer briefly.",
        messages=(ChatMessage(role="user", content=question),),
    )
    return provider.generate(req)


class EchoProvider:
    """A second provider; satisfies the Protocol without inheriting from it."""

    def __init__(self) -> None:
        self.call_count = 0

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.call_count += 1
        return GenerationResponse(
            text=request.messages[-1].content,
            model="echo-1",
            provider="echo",
            usage=None,
            finish_reason="stop",
            latency_ms=0.0,
        )


class FailingProvider:
    def __init__(self) -> None:
        self.call_count = 0

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.call_count += 1
        raise ProviderTimeoutError("Provider timed out.", provider="failing")


def test_application_code_accepts_any_provider() -> None:
    providers: list[LLMProvider] = [MockProvider(text="Mocked."), EchoProvider()]
    results = [answer(p, "How many events?") for p in providers]
    assert [r.text for r in results] == ["Mocked.", "How many events?"]
    assert [r.provider for r in results] == ["mock", "echo"]
    assert all(isinstance(r, GenerationResponse) for r in results)
    assert not isinstance(providers[1], MockProvider)


def test_provider_receives_validated_request() -> None:
    mock = MockProvider()
    answer(mock, "Q?")
    (sent,) = mock.requests
    assert sent.system_prompt == "Answer briefly."
    assert sent.messages == (user("Q?"),)


def test_provider_errors_propagate_unchanged() -> None:
    failing = FailingProvider()
    with pytest.raises(ProviderTimeoutError) as exc:
        answer(failing, "Q?")
    assert exc.value.provider == "failing"
    assert failing.call_count == 1


@pytest.mark.parametrize("question", ["", "   "])
def test_invalid_input_fails_before_generation(question: str) -> None:
    providers = (MockProvider(), FailingProvider())
    for provider in providers:
        with pytest.raises(ValidationError):
            answer(provider, question)
        assert provider.call_count == 0


# --- AFT-040: optional output schema ----------------------------------------


def test_output_schema_defaults_to_none_and_keeps_text() -> None:
    message = ChatMessage(role="user", content="Hi")
    assert GenerationRequest(messages=(message,)).output_schema is None
    schema = '{"type": "object"}'
    request = GenerationRequest(messages=(message,), output_schema=schema)
    assert request.output_schema == schema


@pytest.mark.parametrize("schema", ["", "not json", "[]", "1", "null", {"a": 1}])
def test_output_schema_must_be_a_json_object_as_text(schema: object) -> None:
    message = ChatMessage(role="user", content="Hi")
    with pytest.raises(ValidationError):
        GenerationRequest(messages=(message,), output_schema=schema)


def test_mock_refuses_a_schema_unless_configured() -> None:
    request = GenerationRequest(
        messages=(ChatMessage(role="user", content="Hi"),),
        output_schema='{"type": "object"}',
    )
    provider = MockProvider()
    with pytest.raises(ProviderRequestError):
        provider.generate(request)
    assert provider.call_count == 0
    assert MockProvider(output_schema=True).generate(request).text
