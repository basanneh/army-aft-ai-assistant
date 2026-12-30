"""AFT-019: ClaudeProvider. Offline: the real Anthropic SDK over a mock transport.

No credentials, paid API calls or network access: every request goes to an
``httpx2.MockTransport`` and an autouse fixture makes any real socket connect fail.
"""

from __future__ import annotations

import json
import logging
import math
import socket
import traceback
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from backend.llm import (
    CLAUDE_MODELS,
    DEFAULT_CLAUDE_MODEL,
    ChatMessage,
    ClaudeProvider,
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
from backend.llm.claude import ANTHROPIC_API_URL

FAKE_KEY = "sk-ant-test-FAKE-KEY-0000"
USER_SECRET = "USER-CONTENT-SENTINEL-41"
SYSTEM_SECRET = "SYSTEM-PROMPT-SENTINEL-42"
VENDOR_SECRET = "VENDOR-BODY-SENTINEL-43"
SENSITIVE = (FAKE_KEY, USER_SECRET, SYSTEM_SECRET, VENDOR_SECRET)
BASE_URL = ANTHROPIC_API_URL  # official endpoint; the mock transport keeps it offline


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    # Hermetic: the developer's shell must not change SDK behaviour here.
    for name in ("ANTHROPIC_CUSTOM_HEADERS", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def message_json(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": "Answer."}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 3},
    }
    body.update(overrides)
    return body


class Transport:
    """Records outbound requests and replies with a canned response or error."""

    def __init__(self, reply: Callable[[httpx2.Request], httpx2.Response]) -> None:
        self.reply = reply
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.reply(request)

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]


def ok(
    body: dict[str, Any] | None = None,
) -> Callable[[httpx2.Request], httpx2.Response]:
    return lambda request: httpx2.Response(200, json=body or message_json())


def status(code: int, error_type: str = "api_error") -> Callable[..., httpx2.Response]:
    body = {"type": "error", "error": {"type": error_type, "message": VENDOR_SECRET}}
    return lambda request: httpx2.Response(code, json=body)


def raising(exc: type[Exception]) -> Callable[[httpx2.Request], httpx2.Response]:
    def reply(request: httpx2.Request) -> httpx2.Response:
        raise exc(VENDOR_SECRET, request=request)

    return reply


def client_for(transport: Transport, **kwargs: Any) -> anthropic.Anthropic:
    options: dict[str, Any] = {
        "api_key": FAKE_KEY,
        "base_url": BASE_URL,
        "max_retries": 0,
    }
    options.update(kwargs)
    return anthropic.Anthropic(
        http_client=httpx2.Client(transport=httpx2.MockTransport(transport)), **options
    )


def provider_for(
    reply: Callable[[httpx2.Request], httpx2.Response] | None = None,
) -> tuple[ClaudeProvider, Transport]:
    transport = Transport(reply or ok())
    return ClaudeProvider(client_for(transport)), transport


def request(*messages: ChatMessage, **fields: Any) -> GenerationRequest:
    return GenerationRequest(
        messages=messages or (ChatMessage(role="user", content=USER_SECRET),), **fields
    )


def assert_sanitized(error: BaseException, caplog: pytest.LogCaptureFixture) -> None:
    rendered = "".join(traceback.format_exception(error)) + str(error) + repr(error)
    for value in SENSITIVE:
        assert value not in rendered
        assert value not in caplog.text
    assert error.__cause__ is None
    # Raised outside any except block: no vendor exception is attached at all
    # (``from None`` alone would only hide __context__, not remove it).
    assert error.__context__ is None


# --- C2: request conversion (transport level) -------------------------------


def test_outbound_request_format() -> None:
    provider, transport = provider_for()
    text = "  Line 1\n\n- **bold** item\n    indented\n"
    provider.generate(
        request(
            ChatMessage(role="user", content="First?"),
            ChatMessage(role="assistant", content="Reply."),
            ChatMessage(role="user", content=text),
            system_prompt="Cite ATP 7-22.02.\n",
            max_tokens=256,
        )
    )
    (sent,) = transport.requests
    assert sent.method == "POST"
    assert sent.url.path == "/v1/messages"
    assert sent.url.scheme == "https"
    assert sent.url.host == "api.anthropic.com"  # only the official endpoint
    assert FAKE_KEY in sent.headers["authorization"]  # SDK 2.25 auth header
    assert json.loads(sent.content) == {
        "model": "claude-haiku-5-5",
        "max_tokens": 256,
        "messages": [
            {"role": "user", "content": "First?"},
            {"role": "assistant", "content": "Reply."},
            {"role": "user", "content": text},
        ],
        "system": "Cite ATP 7-22.02.\n",
        "thinking": {"type": "disabled"},
    }


def test_absent_system_prompt_is_omitted() -> None:
    provider, transport = provider_for()
    provider.generate(request())
    (body,) = transport.bodies
    assert "system" not in body
    for unsupported in ("temperature", "top_p", "top_k", "tools", "output_config"):
        assert unsupported not in body


def test_default_max_tokens_forwarded() -> None:
    provider, transport = provider_for()
    provider.generate(request())
    assert transport.bodies[0]["max_tokens"] == 512


@pytest.mark.parametrize(
    "fields",
    [{"temperature": 0.5}, {"temperature": 1.0}, {"max_tokens": 128_001}],
    ids=["temperature-0.5", "temperature-1.0", "max-tokens"],
)
def test_unsupported_options_rejected_before_network(fields: dict[str, Any]) -> None:
    provider, transport = provider_for()
    with pytest.raises(ProviderRequestError):
        provider.generate(request(**fields))
    assert transport.requests == []


def test_trailing_assistant_turn_rejected_before_network() -> None:
    provider, transport = provider_for()
    with pytest.raises(ProviderRequestError):
        provider.generate(
            request(
                ChatMessage(role="user", content="Hi"),
                ChatMessage(role="assistant", content="Prefill"),
            )
        )
    assert transport.requests == []


def test_max_output_tokens_boundary_accepted() -> None:
    provider, transport = provider_for()
    provider.generate(request(max_tokens=128_000))
    assert transport.bodies[0]["max_tokens"] == 128_000


def test_rejects_unvalidated_request() -> None:
    provider, transport = provider_for()
    with pytest.raises(TypeError):
        provider.generate({"messages": []})  # type: ignore[arg-type]
    assert transport.requests == []


# --- C1/C5: configuration ----------------------------------------------------


def test_construction_makes_no_request() -> None:
    transport = Transport(ok())
    ClaudeProvider(client_for(transport))
    assert transport.requests == []


def test_rejects_unsupported_model() -> None:
    with pytest.raises(ProviderConfigurationError):
        ClaudeProvider(client_for(Transport(ok())), model="claude-opus-5-6")


def test_rejects_client_with_retries() -> None:
    with pytest.raises(ProviderConfigurationError):
        ClaudeProvider(client_for(Transport(ok()), max_retries=2))


def test_rejects_non_sdk_client() -> None:
    with pytest.raises(ProviderConfigurationError):
        ClaudeProvider(SimpleNamespace(max_retries=0))  # type: ignore[arg-type]


@pytest.mark.parametrize("timeout", [0, -1.0, math.nan, math.inf, True, "30"])
def test_rejects_invalid_timeout(timeout: object) -> None:
    with pytest.raises(ProviderConfigurationError):
        ClaudeProvider(client_for(Transport(ok())), timeout=timeout)  # type: ignore[arg-type]


def test_timeout_is_sent_per_request() -> None:
    seen: list[object] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.extensions.get("timeout"))
        return httpx2.Response(200, json=message_json())

    transport = Transport(reply)
    ClaudeProvider(client_for(transport), timeout=12.5).generate(request())
    assert seen and all(v == 12.5 for v in seen[0].values())  # type: ignore[union-attr]


def test_capability_registry_is_read_only() -> None:
    # Sonnet 5.6 is the AFT-040 evaluation judge; the default is unchanged.
    assert set(CLAUDE_MODELS) == {"claude-haiku-5-5", "claude-sonnet-5-6"}
    assert DEFAULT_CLAUDE_MODEL == "claude-haiku-5-5"
    with pytest.raises(TypeError):
        CLAUDE_MODELS["other"] = CLAUDE_MODELS["claude-haiku-5-5"]  # type: ignore[index]
    with pytest.raises(AttributeError):
        CLAUDE_MODELS["claude-haiku-5-5"].thinking_type = "adaptive"  # type: ignore[misc]


def test_thinking_param_is_fresh_per_request() -> None:
    provider, transport = provider_for()
    provider.generate(request())
    provider.generate(request())
    assert [b["thinking"] for b in transport.bodies] == [{"type": "disabled"}] * 2


@pytest.mark.parametrize("value", [None, "", "   "])
def test_from_env_requires_key(value: str | None) -> None:
    environ = {} if value is None else {"ANTHROPIC_API_KEY": value}
    with pytest.raises(ProviderConfigurationError) as exc:
        ClaudeProvider.from_env(environ=environ)
    assert "ANTHROPIC_API_KEY" in str(exc.value)


def test_from_env_pins_key_endpoint_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Environment overrides that the SDK would otherwise honour must not apply.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://unintended.example")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "other-token")
    provider = ClaudeProvider.from_env(
        environ={"ANTHROPIC_API_KEY": FAKE_KEY}, timeout=5
    )
    client = provider._client
    assert str(client.base_url).rstrip("/") == ANTHROPIC_API_URL
    assert client.api_key == FAKE_KEY
    assert client.auth_token is None
    assert client.max_retries == 0
    assert provider.model == "claude-haiku-5-5"


def test_from_env_reads_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    assert ClaudeProvider.from_env()._client.api_key == FAKE_KEY


def test_from_env_error_hides_key() -> None:
    with pytest.raises(ProviderConfigurationError) as exc:
        ClaudeProvider.from_env(environ={"ANTHROPIC_API_KEY": FAKE_KEY}, timeout=-1)
    assert FAKE_KEY not in str(exc.value)


# --- C3: response conversion ------------------------------------------------


def test_multiple_text_blocks_joined_in_order() -> None:
    blocks = [
        {"type": "text", "text": "Part one.\n"},
        {"type": "text", "text": "  Part two."},
    ]
    provider, _ = provider_for(ok(message_json(content=blocks)))
    assert provider.generate(request()).text == "Part one.\n  Part two."


def test_thinking_blocks_skipped() -> None:
    blocks = [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "redacted_thinking", "data": "xyz"},
        {"type": "text", "text": "Answer."},
    ]
    provider, _ = provider_for(ok(message_json(content=blocks)))
    assert provider.generate(request()).text == "Answer."


def test_response_metadata_and_usage() -> None:
    body = message_json(
        model="claude-haiku-5-5-reported",
        usage={"input_tokens": 40, "output_tokens": 9},
    )
    provider, _ = provider_for(ok(body))
    resp = provider.generate(request())
    assert isinstance(resp, GenerationResponse)
    assert resp.provider == "claude"
    assert resp.model == "claude-haiku-5-5-reported"  # the returned identifier
    assert resp.usage == TokenUsage(input_tokens=40, output_tokens=9)
    assert resp.usage is not None and resp.usage.total_tokens == 49
    assert resp.latency_ms >= 0 and math.isfinite(resp.latency_ms)


def test_cache_tokens_not_added_to_input_tokens() -> None:
    usage = {
        "input_tokens": 10,
        "output_tokens": 2,
        "cache_read_input_tokens": 500,
        "cache_creation_input_tokens": 100,
    }
    provider, _ = provider_for(ok(message_json(usage=usage)))
    assert provider.generate(request()).usage == TokenUsage(
        input_tokens=10, output_tokens=2
    )


def test_missing_usage_is_none() -> None:
    provider, _ = provider_for(ok(message_json(usage=None)))
    assert provider.generate(request()).usage is None


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("refusal", "other"),
        ("pause_turn", "other"),
        ("model_context_window_exceeded", "other"),
        ("a_future_reason", "other"),
    ],
)
def test_stop_reason_normalization(stop_reason: str, expected: str) -> None:
    provider, _ = provider_for(ok(message_json(stop_reason=stop_reason)))
    assert provider.generate(request()).finish_reason == expected


def test_truncated_empty_response_is_valid() -> None:
    provider, _ = provider_for(ok(message_json(content=[], stop_reason="max_tokens")))
    resp = provider.generate(request())
    assert (resp.text, resp.finish_reason) == ("", "length")


def test_empty_completed_response_is_valid() -> None:
    provider, _ = provider_for(ok(message_json(content=[])))
    assert provider.generate(request()).text == ""


@pytest.mark.parametrize(
    "overrides",
    [
        {"content": None},
        {"content": "text"},
        {"content": [{"type": "text"}]},
        {"content": [{"type": "text", "text": 5}]},
        {"content": [{"type": "tool_use", "id": "t", "name": "x", "input": {}}]},
        {
            "content": [
                {
                    "type": "server_tool_use",
                    "id": "s",
                    "name": "web_search",
                    "input": {},
                }
            ]
        },
        {"content": [{"no_type": True}]},
        {"stop_reason": None},
        {"stop_reason": "tool_use"},
        {"stop_reason": 3},
        {"model": None},
        {"model": "  "},
        {"usage": {"input_tokens": -1, "output_tokens": 2}},
        {"usage": {"input_tokens": "12", "output_tokens": 2}},
        {"usage": {"input_tokens": 1.5, "output_tokens": 2}},
        {"usage": {"output_tokens": 2}},
        {"usage": "lots"},
    ],
)
def test_malformed_responses_raise_response_error(
    overrides: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    body = message_json(**overrides)
    provider, _ = provider_for(ok(body))
    with pytest.raises(ProviderResponseError) as exc:
        provider.generate(request())
    assert exc.value.provider == "claude"
    assert_sanitized(exc.value, caplog)


@pytest.mark.parametrize("drop", ["content", "stop_reason", "model"])
def test_missing_required_fields_raise_response_error(drop: str) -> None:
    body = message_json()
    del body[drop]
    provider, _ = provider_for(ok(body))
    with pytest.raises(ProviderResponseError):
        provider.generate(request())


@pytest.mark.parametrize(
    ("content_type", "body"),
    [
        ("text/html", f"<html>{VENDOR_SECRET}</html>"),
        ("application/json", "[]"),
        ("application/json", "null"),
    ],
    ids=["html", "json-array", "json-null"],
)
def test_non_message_bodies_raise_response_error(
    content_type: str, body: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    provider, transport = provider_for(
        lambda r: httpx2.Response(
            200, headers={"content-type": content_type}, text=body
        )
    )
    with pytest.raises(ProviderResponseError) as exc:
        provider.generate(request())
    assert len(transport.requests) == 1
    assert_sanitized(exc.value, caplog)


# --- C9: invalid JSON bodies ------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        "{" + VENDOR_SECRET,
        json.dumps(message_json(content=[{"type": "text", "text": VENDOR_SECRET}]))[
            :-20
        ],
        "",
    ],
    ids=["invalid-json", "truncated-json", "empty-body"],
)
def test_invalid_json_body_raises_response_error(
    body: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    provider, transport = provider_for(
        lambda r: httpx2.Response(
            200, headers={"content-type": "application/json"}, text=body
        )
    )
    with pytest.raises(ProviderResponseError) as exc:
        provider.generate(request(system_prompt=SYSTEM_SECRET))
    assert "not valid JSON" in str(exc.value)
    assert len(transport.requests) == 1
    assert_sanitized(exc.value, caplog)  # no JSONDecodeError (and its .doc) kept


# --- C4: error translation --------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (raising(httpx2.ReadTimeout), ProviderTimeoutError),
        (raising(httpx2.ConnectTimeout), ProviderTimeoutError),
        (raising(httpx2.ConnectError), ProviderUnavailableError),
        (status(401, "authentication_error"), ProviderAuthenticationError),
        (status(403, "permission_error"), ProviderAuthenticationError),
        (status(429, "rate_limit_error"), ProviderRateLimitError),
        (status(504, "timeout_error"), ProviderTimeoutError),
        (status(529, "overloaded_error"), ProviderUnavailableError),
        (status(500, "api_error"), ProviderUnavailableError),
        (status(503, "api_error"), ProviderUnavailableError),
        (status(404, "not_found_error"), ProviderConfigurationError),
        (status(400, "invalid_request_error"), ProviderRequestError),
        (status(413, "request_too_large"), ProviderRequestError),
        (status(422, "invalid_request_error"), ProviderRequestError),
        (status(408, "timeout_error"), ProviderTimeoutError),
        (status(402, "billing_error"), ProviderConfigurationError),
        (status(431, "invalid_request_error"), ProviderRequestError),
        # 409: resource-state conflict; no accurate category, so generic.
        (status(409, "conflict_error"), ProviderError),
        (status(418, "api_error"), ProviderError),
    ],
)
def test_sdk_errors_translated(
    reply: Callable[[httpx2.Request], httpx2.Response],
    expected: type[ProviderError],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)  # production level; see the SDK DEBUG test
    provider, transport = provider_for(reply)
    with pytest.raises(ProviderError) as exc:
        provider.generate(
            request(
                ChatMessage(role="user", content=USER_SECRET),
                system_prompt=SYSTEM_SECRET,
            )
        )
    assert type(exc.value) is expected
    assert exc.value.provider == "claude"
    assert len(transport.requests) == 1  # no automatic retries
    assert_sanitized(exc.value, caplog)


def test_error_category_is_logged_without_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="backend.llm.claude")
    provider, _ = provider_for(status(429, "rate_limit_error"))
    with pytest.raises(ProviderRateLimitError):
        provider.generate(request(system_prompt=SYSTEM_SECRET))
    (record,) = [r for r in caplog.records if r.name == "backend.llm.claude"]
    assert record.error_category == "ProviderRateLimitError"  # type: ignore[attr-defined]
    assert not hasattr(record, "model")  # AFT-022 C13: model strings are not logged


def test_success_logs_metadata_only(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)  # production level; see the SDK DEBUG test
    provider, _ = provider_for()
    provider.generate(request(system_prompt=SYSTEM_SECRET))
    (record,) = [r for r in caplog.records if r.name == "backend.llm.claude"]
    assert (record.input_tokens, record.output_tokens) == (12, 3)  # type: ignore[attr-defined]
    assert record.finish_reason == "stop"  # type: ignore[attr-defined]
    for value in (*SENSITIVE, "Answer."):
        assert value not in caplog.text
        assert value not in str(record.__dict__)


CONFIDENTIAL_MODEL = "acct-7731.internal-deployment/CONFIDENTIAL-MODEL-SENTINEL-67"


def all_record_fields(caplog: pytest.LogCaptureFixture, prefix: str) -> str:
    """Every attribute of every matching record (structured ``extra`` included),
    plus the formatted message."""
    return "".join(
        r.getMessage() + repr(vars(r))
        for r in caplog.records
        if r.name.startswith(prefix)
    )


def test_success_does_not_log_a_confidential_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="backend")
    provider, _ = provider_for(ok(message_json(model=CONFIDENTIAL_MODEL)))
    response = provider.generate(request())
    assert response.model == CONFIDENTIAL_MODEL  # preserved in the response
    fields = all_record_fields(caplog, "backend.llm.claude")
    assert "claude generation completed" in fields
    assert "SENTINEL-67" not in fields
    assert "claude-haiku-5-5" not in fields


@pytest.mark.parametrize(
    ("reply", "failure_logged"),
    [
        (status(429, "rate_limit_error"), True),
        # Rejected while converting the response: no failure record is written.
        (ok(message_json(model=CONFIDENTIAL_MODEL, stop_reason=None)), False),
    ],
    ids=["rate-limit", "malformed-response"],
)
def test_failure_does_not_log_a_confidential_model(
    reply: Callable[[httpx2.Request], httpx2.Response],
    failure_logged: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="backend")
    provider, _ = provider_for(reply)
    # Simulates a confidential configured deployment id (test only; real
    # construction accepts only models with a verified capability entry).
    provider._model = CONFIDENTIAL_MODEL  # type: ignore[attr-defined]
    with pytest.raises(ProviderError):
        provider.generate(request())
    fields = all_record_fields(caplog, "backend.llm.claude")
    assert ("claude generation failed" in fields) is failure_logged
    assert "SENTINEL-67" not in fields


# --- C1/C5: reuse, substitution, no fallback ---------------------------------


def test_injected_client_is_reused() -> None:
    transport = Transport(ok())
    client = client_for(transport)
    provider = ClaudeProvider(client)
    provider.generate(request())
    provider.generate(request())
    assert provider._client is client
    assert len(transport.requests) == 2


def test_failure_does_not_fall_back_to_mock() -> None:
    provider, transport = provider_for(status(529, "overloaded_error"))
    with pytest.raises(ProviderUnavailableError):
        provider.generate(request())
    assert len(transport.requests) == 1


def ask(provider: LLMProvider, question: str) -> GenerationResponse:
    """Application code: depends only on the Protocol."""
    return provider.generate(
        GenerationRequest(messages=(ChatMessage(role="user", content=question),))
    )


def test_provider_substitution() -> None:
    claude, _ = provider_for(
        ok(message_json(content=[{"type": "text", "text": "From Claude."}]))
    )
    providers: list[LLMProvider] = [claude, MockProvider(text="From mock.")]
    results = [ask(p, "Q?") for p in providers]
    assert [r.text for r in results] == ["From Claude.", "From mock."]
    assert [r.provider for r in results] == ["claude", "mock"]
    assert all(isinstance(r, GenerationResponse) for r in results)


def test_sdk_debug_logging_exposes_request_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Documents a limitation: the SDK's own DEBUG logs include request bodies.

    ClaudeProvider never logs content, but the ``anthropic`` logger at DEBUG
    writes the full request options (messages, system prompt). Production must
    keep the ``anthropic`` logger at INFO or above and leave ``ANTHROPIC_LOG``
    unset.
    """
    # The last call sets the capture handler level, so DEBUG goes last.
    caplog.set_level(logging.INFO, logger="backend.llm.claude")
    caplog.set_level(logging.DEBUG, logger="anthropic")
    provider, _ = provider_for()
    provider.generate(request(system_prompt=SYSTEM_SECRET))
    sdk_text = "\n".join(
        r.getMessage() for r in caplog.records if r.name.startswith("anthropic")
    )
    assert SYSTEM_SECRET in sdk_text
    ours = [r for r in caplog.records if r.name == "backend.llm.claude"]
    assert ours and all(SYSTEM_SECRET not in r.getMessage() for r in ours)


def test_sdk_strict_validation_error_translated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # With strict SDK validation the SDK itself rejects a malformed body.
    transport = Transport(ok(message_json(content=VENDOR_SECRET)))
    client = client_for(transport, _strict_response_validation=True)
    with pytest.raises(ProviderResponseError) as exc:
        ClaudeProvider(client).generate(request())
    assert_sanitized(exc.value, caplog)


def test_billing_error_message_is_fixed() -> None:
    provider, _ = provider_for(status(402, "billing_error"))
    with pytest.raises(ProviderConfigurationError) as exc:
        provider.generate(request())
    assert str(exc.value).startswith("Claude account billing problem")
    assert "HTTP 402" in str(exc.value)


# --- C11: injected client endpoint -----------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "https://api.anthropic.com",
        "https://api.anthropic.com/",
        "HTTPS://API.ANTHROPIC.COM",
    ],
)
def test_official_endpoint_accepted(base_url: str) -> None:
    transport = Transport(ok())
    provider = ClaudeProvider(client_for(transport, base_url=base_url))
    provider.generate(request())
    assert transport.requests[0].url.host == "api.anthropic.com"


@pytest.mark.parametrize(
    "base_url",
    [
        "http://api.anthropic.com",
        "https://attacker.example",
        "https://api.anthropic.com.attacker.example",
        "https://api.anthropic.com:8443",
        "https://api.anthropic.com/proxy",
        "https://user:pw@api.anthropic.com",
        "https://api.anthropic.com/?x=1",
        "http://127.0.0.1:8080",
    ],
)
def test_unauthorized_endpoint_rejected_before_network(base_url: str) -> None:
    transport = Transport(ok())
    with pytest.raises(ProviderConfigurationError) as exc:
        ClaudeProvider(client_for(transport, base_url=base_url))
    assert transport.requests == []
    assert "attacker" not in str(exc.value) and "pw" not in str(exc.value)


def test_client_from_anthropic_base_url_env_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://attacker.example")
    transport = Transport(ok())
    client = anthropic.Anthropic(
        api_key=FAKE_KEY,
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(transport)),
    )
    assert client.base_url.host == "attacker.example"  # the SDK honoured it
    with pytest.raises(ProviderConfigurationError):
        ClaudeProvider(client)
    assert transport.requests == []


# --- C12: environment custom headers ---------------------------------------


def test_from_env_rejects_custom_headers_in_process_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "ANTHROPIC_CUSTOM_HEADERS", "Authorization: Bearer other-token\nX-Leak: 1"
    )
    with pytest.raises(ProviderConfigurationError) as exc:
        ClaudeProvider.from_env(environ={"ANTHROPIC_API_KEY": FAKE_KEY})
    assert "ANTHROPIC_CUSTOM_HEADERS" in str(exc.value)
    assert "other-token" not in str(exc.value)


def test_from_env_rejects_custom_headers_in_given_environ() -> None:
    with pytest.raises(ProviderConfigurationError):
        ClaudeProvider.from_env(
            environ={
                "ANTHROPIC_API_KEY": FAKE_KEY,
                "ANTHROPIC_CUSTOM_HEADERS": "X-Extra: 1",
            }
        )


def test_from_env_does_not_modify_process_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "X-Extra: 1")
    with pytest.raises(ProviderConfigurationError):
        ClaudeProvider.from_env(environ={"ANTHROPIC_API_KEY": FAKE_KEY})
    import os

    assert os.environ["ANTHROPIC_CUSTOM_HEADERS"] == "X-Extra: 1"


def test_sdk_merges_env_custom_headers_over_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Characterizes the SDK behaviour that C12 guards against."""
    monkeypatch.setenv(
        "ANTHROPIC_CUSTOM_HEADERS", "Authorization: Bearer other-token\nX-Leak: 1"
    )
    transport = Transport(ok())
    client = client_for(transport)
    client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=5,
        messages=[{"role": "user", "content": "hi"}],
    )
    sent = transport.requests[0]
    assert sent.headers["authorization"] == "Bearer other-token"
    assert sent.headers["x-leak"] == "1"


def test_from_env_sends_only_intended_key_and_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # from_env builds the real client; swap in an offline transport afterwards
    # to observe the exact outbound request (same client, headers and URL).
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "other-token")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://attacker.example")
    provider = ClaudeProvider.from_env(environ={"ANTHROPIC_API_KEY": FAKE_KEY})
    transport = Transport(ok())
    provider._client._client = httpx2.Client(transport=httpx2.MockTransport(transport))
    provider.generate(request())
    (sent,) = transport.requests
    assert str(sent.url) == "https://api.anthropic.com/v1/messages"
    assert sent.headers["authorization"] == f"Bearer {FAKE_KEY}"
    assert "other-token" not in str(sent.headers)
    assert not [h for h in sent.headers if h.startswith("x-leak")]


# --- AFT-040: structured output ---------------------------------------------


def test_schema_is_refused_before_network_for_an_unsupported_model() -> None:
    provider, transport = provider_for()  # the generator's model
    with pytest.raises(ProviderRequestError, match="structured output"):
        provider.generate(request(output_schema='{"type": "object"}'))
    assert transport.requests == []


def test_judge_model_request_with_and_without_a_schema() -> None:
    transport = Transport(ok())
    provider = ClaudeProvider(client_for(transport), model="claude-sonnet-5-6")
    provider.generate(request())
    provider.generate(request(output_schema='{"type": "object"}'))
    plain, structured = transport.bodies
    assert plain["output_config"] == {"effort": "medium"}
    assert structured["output_config"] == {
        "effort": "medium",
        "format": {"type": "json_schema", "schema": {"type": "object"}},
    }
    assert plain["thinking"] == structured["thinking"] == {"type": "adaptive"}


def test_schema_enforcement_failure_is_not_a_normal_stop() -> None:
    transport = Transport(ok(message_json(stop_reason="schema_enforcement_failed")))
    provider = ClaudeProvider(client_for(transport), model="claude-sonnet-5-6")
    response = provider.generate(request(output_schema='{"type": "object"}'))
    assert response.finish_reason == "other"
