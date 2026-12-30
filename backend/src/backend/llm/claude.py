"""Claude provider: the AFT-018 interface over the Anthropic Messages API (AFT-019).

:class:`ClaudeProvider` satisfies :class:`~backend.llm.providers.LLMProvider`
structurally. It makes one synchronous, non-streaming Messages API call per
:meth:`ClaudeProvider.generate` and converts the result to the provider-
independent :class:`~backend.llm.models.GenerationResponse`. No SDK type
crosses the interface.

A request's ``output_schema`` is sent as ``output_config.format`` for models
that support it and refused before any network call otherwise (AFT-040).

Not supported here: streaming, tool calling, prompt caching, retries, fallback
and provider routing. The SDK client is built with ``max_retries=0`` and every
failure is raised as a :class:`~backend.llm.providers.ProviderError`; nothing
falls back to :class:`~backend.llm.mock.MockProvider`.

Security: the API key comes only from ``ANTHROPIC_API_KEY`` (or the caller's
injected client) and is never logged. Logs carry operational metadata only:
provider, latency, token counts, finish reason and error category. They never
include prompts, messages, system prompts, response text or model strings (the
model is kept in ``GenerationResponse.model``; AFT-022 C13). Translated
errors have fixed messages and are raised outside the ``except`` block with
``from None``, so they carry neither a ``__cause__`` nor a ``__context__``.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter
from types import MappingProxyType
from typing import Any

import anthropic
from pydantic import ValidationError

from backend.llm.models import (
    FinishReason,
    GenerationRequest,
    GenerationResponse,
    TokenUsage,
)
from backend.llm.providers import (
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)

logger = logging.getLogger(__name__)

CLAUDE_PROVIDER_ID = "claude"
DEFAULT_CLAUDE_MODEL = "claude-haiku-5-5"
DEFAULT_TIMEOUT_SECONDS = 30.0
ANTHROPIC_API_URL = "https://api.anthropic.com"
"""Pinned in :meth:`ClaudeProvider.from_env`, so ``ANTHROPIC_BASE_URL`` in the
environment cannot redirect the API key to another endpoint."""
API_KEY_ENV = "ANTHROPIC_API_KEY"
CUSTOM_HEADERS_ENV = "ANTHROPIC_CUSTOM_HEADERS"
"""Read by the SDK from the process environment and merged after the auth
header, so it could replace ``Authorization`` or add headers. The SDK offers no
switch to disable it, so :meth:`ClaudeProvider.from_env` refuses to run while it
is set."""


@dataclass(frozen=True, slots=True)
class ClaudeModelCapabilities:
    """Request rules verified for one model (scalars only, so immutable)."""

    max_output_tokens: int
    accepts_temperature: bool
    """False: no sampling parameter is sent; only the default 0.0 is accepted."""
    thinking_type: str
    """Sent as ``thinking={"type": thinking_type}`` (a fresh dict per request)."""
    effort: str | None = None
    """Sent as ``output_config.effort``; ``None`` sends nothing."""
    structured_output: bool = False
    """True once schema-constrained output (``output_config.format``) has been
    checked for the model. False: a request with a schema is refused."""


CLAUDE_MODELS: Mapping[str, ClaudeModelCapabilities] = MappingProxyType(
    {
        # Claude Haiku 5.5: 128K output; non-default sampling parameters
        # return 400; thinking is adaptive by default and "disabled" is
        # accepted at effort low/medium/high (default medium, not sent);
        # a trailing assistant turn (prefill) returns 400.
        "claude-haiku-5-5": ClaudeModelCapabilities(
            max_output_tokens=128_000,
            accepts_temperature=False,
            thinking_type="disabled",
        ),
        # Claude Sonnet 5.6, the AFT-040 evaluation judge: 128K output;
        # sampling parameters and prefill return 400; thinking cannot be
        # disabled ("disabled" returns 400) and counts toward max_tokens;
        # effort defaults to medium, sent explicitly so runs are reproducible;
        # output_config.format is supported, and output that never matches the
        # schema stops with "schema_enforcement_failed" (normalized to
        # "other"). Checked in the official documentation on 2026-12-30.
        "claude-sonnet-5-6": ClaudeModelCapabilities(
            max_output_tokens=128_000,
            accepts_temperature=False,
            thinking_type="adaptive",
            effort="medium",
            structured_output=True,
        ),
    }
)
"""Supported models. Add one only after checking its documented parameters."""

_STOP_REASONS: Mapping[str, FinishReason] = MappingProxyType(
    {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}
)
_SKIPPED_BLOCKS = frozenset({"thinking", "redacted_thinking"})


class ClaudeProvider:
    """Synchronous text generation with Claude.

    ``client`` is an injected ``anthropic.Anthropic`` (reused for every call).
    It must have ``max_retries == 0`` and the official endpoint
    ``https://api.anthropic.com`` as its ``base_url``. Use :meth:`from_env`
    for the standard environment-based configuration. Construction makes no
    network request.

    Trust boundary: an injected client and its HTTP transport are trusted
    dependencies. The ``base_url`` check stops an endpoint misconfiguration
    (for example ``ANTHROPIC_BASE_URL``); it does not authenticate what a
    custom transport, credential or header configuration does.
    """

    def __init__(
        self,
        client: anthropic.Anthropic,
        *,
        model: str = DEFAULT_CLAUDE_MODEL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if not isinstance(client, anthropic.Anthropic):
            raise ProviderConfigurationError(
                "client must be an anthropic.Anthropic instance",
                provider=CLAUDE_PROVIDER_ID,
            )
        if client.max_retries != 0:
            raise ProviderConfigurationError(
                "client must be configured with max_retries=0",
                provider=CLAUDE_PROVIDER_ID,
            )
        # httpx2 normalizes the URL (lowercase scheme and host, trailing slash);
        # anything but the official HTTPS origin (other host, scheme, port,
        # path, userinfo, query or fragment) changes the string and is refused.
        if str(client.base_url).rstrip("/") != ANTHROPIC_API_URL:
            raise ProviderConfigurationError(
                "client base_url must be the official Anthropic API endpoint",
                provider=CLAUDE_PROVIDER_ID,
            )
        capabilities = CLAUDE_MODELS.get(model) if isinstance(model, str) else None
        if capabilities is None:
            raise ProviderConfigurationError(
                "unsupported Claude model", provider=CLAUDE_PROVIDER_ID
            )
        self._client = client
        self._model = model
        self._capabilities = capabilities
        self._timeout = _check_timeout(timeout)
        self._owns_client = False

    @classmethod
    def from_env(
        cls,
        *,
        model: str = DEFAULT_CLAUDE_MODEL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        environ: Mapping[str, str] | None = None,
    ) -> ClaudeProvider:
        """Build a provider from ``ANTHROPIC_API_KEY``.

        The key and endpoint are passed explicitly, so the SDK consults no
        other credential source (auth token, profiles, federation) and ignores
        ``ANTHROPIC_BASE_URL``. ``ANTHROPIC_CUSTOM_HEADERS`` cannot be disabled
        in the SDK (it is read from the process environment even when
        ``environ`` is given), so its presence in either is a configuration
        error. Retries and the SDK's own OpenTelemetry tracing are disabled.
        The process environment is never modified.
        """
        env = os.environ if environ is None else environ
        if CUSTOM_HEADERS_ENV in os.environ or CUSTOM_HEADERS_ENV in env:
            raise ProviderConfigurationError(
                f"{CUSTOM_HEADERS_ENV} is not supported; unset it",
                provider=CLAUDE_PROVIDER_ID,
            )
        api_key = env.get(API_KEY_ENV, "")
        if not api_key.strip():
            raise ProviderConfigurationError(
                f"{API_KEY_ENV} is not set", provider=CLAUDE_PROVIDER_ID
            )
        timeout = _check_timeout(timeout)
        client = anthropic.Anthropic(
            api_key=api_key,
            base_url=ANTHROPIC_API_URL,
            max_retries=0,
            timeout=timeout,
            # The SDK traces calls when the process has an OpenTelemetry
            # tracer, and an environment variable makes it record prompts.
            open_telemetry={"traces": False, "propagation": False},
        )
        try:
            provider = cls(client, model=model, timeout=timeout)
        except BaseException:
            client.close()
            raise
        provider._owns_client = True
        return provider

    def close(self) -> None:
        """Close the HTTP client if :meth:`from_env` created it (AFT-024).

        An injected client belongs to the caller and is left open. Safe to
        call more than once; the provider cannot be used afterwards.
        """
        if self._owns_client:
            self._client.close()

    @property
    def model(self) -> str:
        return self._model

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest")
        params = self._build_params(request)  # may raise before any network call

        error: ProviderError | None = None
        start = perf_counter()
        try:
            message = self._client.messages.create(**params)
        except anthropic.AnthropicError as exc:
            error = _translate(exc)
        except json.JSONDecodeError:
            # The SDK does not wrap a JSON body that fails to parse; the raw
            # exception holds the whole vendor body in ``.doc``. Not attached.
            error = _malformed("response body is not valid JSON")
        latency_ms = (perf_counter() - start) * 1000.0
        if error is not None:
            # Raised outside the except block: no __context__, no __cause__.
            logger.warning(
                "claude generation failed",
                extra={
                    "provider": CLAUDE_PROVIDER_ID,
                    "error_category": type(error).__name__,
                    "latency_ms": round(latency_ms, 1),
                },
            )
            raise error from None

        response = _convert(message, latency_ms)
        usage = response.usage
        logger.info(
            "claude generation completed",
            extra={
                "provider": CLAUDE_PROVIDER_ID,
                "latency_ms": round(latency_ms, 1),
                "input_tokens": usage.input_tokens if usage else None,
                "output_tokens": usage.output_tokens if usage else None,
                "finish_reason": response.finish_reason,
            },
        )
        return response

    def _build_params(self, request: GenerationRequest) -> dict[str, Any]:
        caps = self._capabilities
        if not caps.accepts_temperature and request.temperature != 0.0:
            raise ProviderRequestError(
                "temperature is not supported for this model; use the default 0.0",
                provider=CLAUDE_PROVIDER_ID,
            )
        if request.max_tokens > caps.max_output_tokens:
            raise ProviderRequestError(
                "max_tokens exceeds the model's output limit",
                provider=CLAUDE_PROVIDER_ID,
            )
        if request.messages[-1].role != "user":
            raise ProviderRequestError(
                "the last message must be a user message (prefill is not supported)",
                provider=CLAUDE_PROVIDER_ID,
            )
        if request.output_schema is not None and not caps.structured_output:
            raise ProviderRequestError(
                "structured output is not supported for this model",
                provider=CLAUDE_PROVIDER_ID,
            )
        params: dict[str, Any] = {
            "model": self._model,
            "max_tokens": request.max_tokens,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in request.messages
            ],
            "thinking": {"type": caps.thinking_type},
            "timeout": self._timeout,
        }
        if request.system_prompt is not None:
            params["system"] = request.system_prompt
        output_config: dict[str, Any] = {}
        if caps.effort is not None:
            output_config["effort"] = caps.effort
        if request.output_schema is not None:
            output_config["format"] = {
                "type": "json_schema",
                "schema": json.loads(request.output_schema),
            }
        if output_config:
            params["output_config"] = output_config
        return params


def _check_timeout(timeout: object) -> float:
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, int | float)
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ProviderConfigurationError(
            "timeout must be a positive, finite number of seconds",
            provider=CLAUDE_PROVIDER_ID,
        )
    return float(timeout)


def _translate(exc: anthropic.AnthropicError) -> ProviderError:
    """Map an SDK exception to a sanitized provider error (most specific first)."""
    status = getattr(exc, "status_code", None)
    suffix = f" (HTTP {status})" if isinstance(status, int) else ""
    p = CLAUDE_PROVIDER_ID
    # APITimeoutError subclasses APIConnectionError: check it first.
    if isinstance(exc, anthropic.APITimeoutError):
        return ProviderTimeoutError("Claude request timed out", provider=p)
    if isinstance(exc, anthropic.RequestTimeoutError):  # 408
        return ProviderTimeoutError(f"Claude request timed out{suffix}", provider=p)
    if isinstance(exc, anthropic.APIConnectionError):
        return ProviderUnavailableError("Could not connect to Claude", provider=p)
    if isinstance(exc, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
        return ProviderAuthenticationError(
            f"Claude rejected the credentials or permissions{suffix}", provider=p
        )
    if isinstance(exc, anthropic.RateLimitError):
        return ProviderRateLimitError(f"Claude rate limit reached{suffix}", provider=p)
    # GatewayTimeoutError and OverloadedError subclass InternalServerError.
    if isinstance(exc, anthropic.GatewayTimeoutError):
        return ProviderTimeoutError(f"Claude gateway timed out{suffix}", provider=p)
    if isinstance(exc, anthropic.InternalServerError):
        return ProviderUnavailableError(
            f"Claude is unavailable or overloaded{suffix}", provider=p
        )
    if isinstance(exc, anthropic.PaymentRequiredError):  # 402 billing_error
        return ProviderConfigurationError(
            f"Claude account billing problem; check the account's credits or plan{suffix}",
            provider=p,
        )
    if isinstance(exc, anthropic.NotFoundError):
        return ProviderConfigurationError(
            f"Claude model or endpoint not found{suffix}", provider=p
        )
    if isinstance(
        exc,
        anthropic.BadRequestError
        | anthropic.ContentTooLargeError
        | anthropic.UnprocessableEntityError
        | anthropic.RequestHeaderFieldsTooLargeError,
    ):
        return ProviderRequestError(f"Claude rejected the request{suffix}", provider=p)
    if isinstance(exc, anthropic.APIResponseValidationError):
        return ProviderResponseError("Claude returned an invalid response", provider=p)
    # 409 conflict_error ("conflicts with a resource's current state") concerns
    # stateful resources, not a stateless messages.create; no existing category
    # describes it accurately, so it stays a generic ProviderError (as do other
    # undocumented statuses).
    return ProviderError(f"Claude request failed{suffix}", provider=p)


def _malformed(detail: str) -> ProviderResponseError:
    # ``detail`` is a fixed description written here, never response content.
    return ProviderResponseError(
        f"Claude returned a malformed response: {detail}", provider=CLAUDE_PROVIDER_ID
    )


def _convert(message: object, latency_ms: float) -> GenerationResponse:
    """Convert an SDK message, checking every field the SDK did not validate.

    The SDK builds response objects without strict validation, so any field
    can be missing or have the wrong type. Structural problems raise
    :class:`ProviderResponseError`; empty or truncated output is legitimate.
    """
    content = getattr(message, "content", None)
    if not isinstance(content, list):
        raise _malformed("content is not a list")
    parts: list[str] = []
    for block in content:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            text = getattr(block, "text", None)
            if not isinstance(text, str):
                raise _malformed("text block without text")
            parts.append(text)
        elif block_type in _SKIPPED_BLOCKS:
            continue
        else:
            # tool_use, server tools, unknown blocks: never treated as an answer.
            raise _malformed("unsupported content block")

    stop_reason = getattr(message, "stop_reason", None)
    if not isinstance(stop_reason, str) or stop_reason == "tool_use":
        raise _malformed("missing or unsupported stop reason")
    finish_reason: FinishReason = _STOP_REASONS.get(stop_reason, "other")

    raw_usage = getattr(message, "usage", None)
    error: ProviderResponseError | None = None
    try:
        usage = (
            None
            if raw_usage is None
            else TokenUsage(
                input_tokens=getattr(raw_usage, "input_tokens", None),  # type: ignore[arg-type]
                output_tokens=getattr(raw_usage, "output_tokens", None),  # type: ignore[arg-type]
            )
        )
        return GenerationResponse(
            text="".join(parts),
            model=getattr(message, "model", None),  # type: ignore[arg-type]
            provider=CLAUDE_PROVIDER_ID,
            usage=usage,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
        )
    except ValidationError:
        error = _malformed("invalid model identifier or token usage")
    raise error from None
