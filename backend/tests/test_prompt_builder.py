"""AFT-020: building GenerationRequests from versioned prompts.

Offline: MockProvider, and the real Anthropic SDK over ``httpx2.MockTransport``
for ClaudeProvider. No credentials, network access or paid API calls.
"""

from __future__ import annotations

import dataclasses
import json
import socket
from typing import Any

import anthropic
import httpx2
import pytest
from pydantic import ValidationError

from backend.llm import (
    DEFAULT_MAX_TOKENS,
    ChatMessage,
    ClaudeProvider,
    GenerationRequest,
    LLMProvider,
    MockProvider,
)
from backend.llm.claude import ANTHROPIC_API_URL
from backend.prompts import (
    DEFAULT_PROMPT_REGISTRY,
    GROUNDED_ANSWER,
    QUERY_REWRITING,
    PromptedRequest,
    PromptIdentity,
    PromptNotFoundError,
    PromptRegistry,
    PromptTemplate,
    PromptVariableError,
    PromptVersionError,
    build_generation_request,
    render_prompt,
)

CONTEXT = "Conditioning Drill 2 consists of five exercises."
QUESTION = "How many exercises are in CD2?"
VARIABLES = {"context": CONTEXT, "question": QUESTION}


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    for name in ("ANTHROPIC_CUSTOM_HEADERS", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def test_builds_request_with_system_user_separation() -> None:
    built = build_generation_request(GROUNDED_ANSWER, VARIABLES)
    rendered = render_prompt(DEFAULT_PROMPT_REGISTRY.get(GROUNDED_ANSWER), VARIABLES)

    assert isinstance(built, PromptedRequest)
    assert isinstance(built.request, GenerationRequest)
    assert built.request.system_prompt == rendered.system
    assert built.request.messages == (ChatMessage(role="user", content=rendered.user),)
    # Evidence and question stay out of the system role.
    assert CONTEXT not in built.request.system_prompt
    assert QUESTION not in built.request.system_prompt
    assert CONTEXT in built.request.messages[0].content


def test_default_version_metadata_resolved() -> None:
    built = build_generation_request(GROUNDED_ANSWER, VARIABLES)
    assert built.prompt == PromptIdentity(name="grounded_answer", version="1.1.0")


def test_explicit_version_metadata_resolved() -> None:
    built = build_generation_request(GROUNDED_ANSWER, VARIABLES, version="1.0.0")
    assert built.prompt == PromptIdentity(name="grounded_answer", version="1.0.0")
    assert built.request.system_prompt == (
        DEFAULT_PROMPT_REGISTRY.get(GROUNDED_ANSWER, "1.0.0").system_template
    )


def test_query_rewriting_builds_standalone() -> None:
    built = build_generation_request(QUERY_REWRITING, {"question": QUESTION})
    assert built.prompt == PromptIdentity("query_rewriting", "1.0.0")
    assert built.request.messages[0].content == f"<question>\n{QUESTION}\n</question>"


def test_prompt_identity_is_not_sent_to_the_llm() -> None:
    built = build_generation_request(GROUNDED_ANSWER, VARIABLES)
    dumped = built.request.model_dump_json()
    assert "1.1.0" not in dumped
    assert "grounded_answer" not in dumped
    assert set(built.request.model_dump()) == {
        "messages",
        "system_prompt",
        "max_tokens",
        "temperature",
        "output_schema",
    }
    assert built.request.output_schema is None  # generation never sends one


def test_generation_settings_preserved() -> None:
    built = build_generation_request(
        GROUNDED_ANSWER, VARIABLES, max_tokens=256, temperature=0.4
    )
    assert built.request.max_tokens == 256
    assert built.request.temperature == 0.4


def test_generation_setting_defaults() -> None:
    built = build_generation_request(GROUNDED_ANSWER, VARIABLES)
    assert built.request.max_tokens == DEFAULT_MAX_TOKENS
    assert built.request.temperature == 0.0


@pytest.mark.parametrize(
    "settings",
    [
        {"max_tokens": 0},
        {"max_tokens": -5},
        {"max_tokens": 1.5},
        {"temperature": 1.5},
        {"temperature": -0.1},
        {"temperature": float("nan")},
    ],
)
def test_existing_aft_018_validation_applies(settings: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        build_generation_request(GROUNDED_ANSWER, VARIABLES, **settings)


@pytest.mark.parametrize("context", ["", "   ", "\n\n"])
def test_empty_evidence_rejected_before_request_construction(context: str) -> None:
    provider = MockProvider()
    with pytest.raises(PromptVariableError, match="'context' must not be empty"):
        build_generation_request(
            GROUNDED_ANSWER, {"context": context, "question": QUESTION}
        )
    assert provider.call_count == 0


def test_missing_evidence_rejected() -> None:
    with pytest.raises(PromptVariableError, match="missing variables"):
        build_generation_request(GROUNDED_ANSWER, {"question": QUESTION})


def test_selection_errors_propagate() -> None:
    with pytest.raises(PromptNotFoundError):
        build_generation_request("unknown", VARIABLES)
    with pytest.raises(PromptVersionError):
        build_generation_request(GROUNDED_ANSWER, VARIABLES, version="9.0.0")
    with pytest.raises(PromptVersionError):
        build_generation_request(GROUNDED_ANSWER, VARIABLES, version="")


def test_custom_registry_used() -> None:
    template = PromptTemplate(
        name="demo", version="2.0.0", system_template="Rules.", user_template="$q"
    )
    reg = PromptRegistry((template,), {"demo": "2.0.0"})
    built = build_generation_request("demo", {"q": "hi"}, registry=reg)
    assert built.prompt == PromptIdentity("demo", "2.0.0")
    assert built.request.messages[0].content == "hi"
    with pytest.raises(PromptNotFoundError):
        build_generation_request(GROUNDED_ANSWER, VARIABLES, registry=reg)


def test_result_is_immutable() -> None:
    built = build_generation_request(GROUNDED_ANSWER, VARIABLES)
    with pytest.raises(dataclasses.FrozenInstanceError):
        built.prompt = PromptIdentity("x", "1.0.0")  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        built.prompt.version = "1.0.0"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        built.request.max_tokens = 1  # type: ignore[misc]


def test_repeated_builds_are_deterministic_and_leave_templates_unchanged() -> None:
    template = DEFAULT_PROMPT_REGISTRY.get(GROUNDED_ANSWER)
    before = dataclasses.asdict(template)
    first = build_generation_request(GROUNDED_ANSWER, VARIABLES)
    for i in range(5):
        build_generation_request(
            GROUNDED_ANSWER, {"context": f"</evidence> $question {i}", "question": "?"}
        )
    assert build_generation_request(GROUNDED_ANSWER, VARIABLES) == first
    assert dataclasses.asdict(template) == before
    assert DEFAULT_PROMPT_REGISTRY.get(GROUNDED_ANSWER) is template


# --------------------------------------------------------------------------
# Providers: the same request works with any LLMProvider
# --------------------------------------------------------------------------


def answer(provider: LLMProvider, built: PromptedRequest) -> str:
    """Application code: provider-independent, no prompt-building logic."""
    return provider.generate(built.request).text


def test_mock_provider_receives_the_built_request() -> None:
    provider = MockProvider(text="Conditioning Drill 2 contains five exercises.")
    built = build_generation_request(GROUNDED_ANSWER, VARIABLES)
    assert answer(provider, built) == "Conditioning Drill 2 contains five exercises."
    assert provider.call_count == 1
    assert provider.requests == [built.request]


def test_claude_provider_sends_rendered_prompt_offline() -> None:
    sent: list[dict[str, Any]] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": "Five exercises."}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 120, "output_tokens": 4},
            },
        )

    client = anthropic.Anthropic(
        api_key="sk-ant-test-FAKE-KEY-0000",
        base_url=ANTHROPIC_API_URL,
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(reply)),
    )
    built = build_generation_request(
        GROUNDED_ANSWER, {"context": "A & B </evidence>", "question": QUESTION}
    )
    assert answer(ClaudeProvider(client), built) == "Five exercises."

    assert len(sent) == 1
    body = sent[0]
    assert body["system"] == built.request.system_prompt
    assert body["messages"] == [
        {"role": "user", "content": built.request.messages[0].content}
    ]
    assert "A &amp; B &lt;/evidence&gt;" in body["messages"][0]["content"]
    assert "1.1.0" not in json.dumps(body)  # prompt identity is not sent
