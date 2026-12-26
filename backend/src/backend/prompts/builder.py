"""Build provider-independent generation requests from prompts (AFT-020).

The builder selects and renders a prompt and returns the AFT-018
:class:`~backend.llm.GenerationRequest` together with the resolved
:class:`~backend.prompts.PromptIdentity`. It never calls a provider:
rendering and inference stay separate. The identity is application metadata
for evaluation and observability and is not part of the request sent to the
LLM.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from backend.llm import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    ChatMessage,
    GenerationRequest,
)
from backend.prompts.definitions import DEFAULT_PROMPT_REGISTRY
from backend.prompts.registry import PromptRegistry
from backend.prompts.rendering import render_prompt
from backend.prompts.templates import PromptIdentity


@dataclass(frozen=True, slots=True)
class PromptedRequest:
    """A generation request and the identity of the prompt that produced it."""

    request: GenerationRequest
    prompt: PromptIdentity


def build_generation_request(
    name: str,
    variables: Mapping[str, object],
    *,
    version: str | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    registry: PromptRegistry = DEFAULT_PROMPT_REGISTRY,
) -> PromptedRequest:
    """Select, render and wrap a prompt as a single-turn request.

    Prompt problems raise :class:`~backend.prompts.PromptError` subclasses;
    invalid ``max_tokens`` or ``temperature`` raise the existing AFT-018
    ``pydantic.ValidationError``. Performs no I/O.
    """
    rendered = render_prompt(registry.get(name, version), variables)
    request = GenerationRequest(
        system_prompt=rendered.system,
        messages=(ChatMessage(role="user", content=rendered.user),),
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return PromptedRequest(request=request, prompt=rendered.identity)
