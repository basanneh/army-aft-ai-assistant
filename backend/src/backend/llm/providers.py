"""The provider Protocol and common provider exceptions (AFT-018).

Application code depends on :class:`LLMProvider`, never on a vendor SDK.
Concrete providers satisfy it structurally: any class with a matching
``generate`` method conforms, without inheriting from it.

Adapters (Claude in AFT-019, Ollama in AFT-039) translate vendor-specific
exceptions into the :class:`ProviderError` hierarchy, so callers handle one set
of errors whatever the provider. Translation rules for adapters:

- Use a fixed message written by the adapter. Never include credentials,
  request content (prompts, messages) or raw vendor responses.
- Prefer ``raise ProviderTimeoutError(...) from None``. If the vendor exception
  is chained for debugging, it must never be logged or returned raw.
- An unrecognized vendor failure becomes the plain :class:`ProviderError`.

This module defines no retry policy, fallback chain or provider routing.
"""

from __future__ import annotations

from typing import Protocol

from backend.llm.models import GenerationRequest, GenerationResponse


class LLMProvider(Protocol):
    """Synchronous, single-response text generation.

    ``generate`` receives an already validated request and returns a validated
    response, or raises a :class:`ProviderError`. Not supported in this
    interface: streaming, tool calling, multimodal input.

    ``GenerationRequest.output_schema`` is optional for providers: one that
    cannot enforce it raises :class:`ProviderRequestError` before any call.
    """

    def generate(self, request: GenerationRequest) -> GenerationResponse: ...


class ProviderError(Exception):
    """Base class for all provider failures.

    ``provider`` optionally names the provider (for example ``"claude"``).
    The message must be safe to log: see the module docstring.
    """

    def __init__(self, message: str, *, provider: str | None = None) -> None:
        super().__init__(message)
        self.provider = provider


class ProviderConfigurationError(ProviderError):
    """The provider is misconfigured: missing key, unknown model, bad option."""


class ProviderAuthenticationError(ProviderError):
    """The provider rejected the credentials or the account lacks permission."""


class ProviderTimeoutError(ProviderError):
    """The request did not complete within the configured time."""


class ProviderRateLimitError(ProviderError):
    """The provider refused the request because a rate or quota limit was hit."""


class ProviderRequestError(ProviderError):
    """The request is invalid or unsupported for this provider or model.

    Raised for requests the provider rejects (for example HTTP 400, 413, 422)
    and for options an adapter refuses before any network call. Added in
    AFT-019.
    """


class ProviderResponseError(ProviderError):
    """The provider returned a malformed, invalid or unusable response."""


class ProviderUnavailableError(ProviderError):
    """The provider could not be reached or reported itself overloaded/down."""
