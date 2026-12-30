"""A deterministic mock provider for tests and offline development (AFT-018).

Everything :class:`MockProvider` returns is simulated: the text, the token
counts and the latency are configured values, not model inference or
measurements. Its ``provider`` identifier is always ``"mock"`` so a simulated
response is never mistaken for a real one.

It makes no network requests and needs no API key or model download. Nothing
selects it automatically: it must never be substituted for a real provider
after a production failure (there is no fallback in this package).
"""

from __future__ import annotations

from backend.llm.models import (
    FinishReason,
    GenerationRequest,
    GenerationResponse,
    TokenUsage,
)
from backend.llm.providers import ProviderError, ProviderRequestError

MOCK_PROVIDER_ID = "mock"
DEFAULT_MOCK_TEXT = "Simulated response."
DEFAULT_MOCK_MODEL = "mock-model"
DEFAULT_MOCK_USAGE = TokenUsage(input_tokens=10, output_tokens=5)


class MockProvider:
    """Returns one configured response, or raises one configured error.

    Satisfies :class:`~backend.llm.providers.LLMProvider` structurally.

    ``call_count`` and ``requests`` record every call (also failed ones). The
    request history lives in memory only, for controlled tests and debugging;
    real providers must not keep or persist prompts this way.

    ``usage=None`` simulates a provider that reports no token counts.

    A request with an ``output_schema`` is refused unless ``output_schema=True``
    is configured. The mock never enforces the schema: ``text`` is returned as
    configured, so tests can also simulate output that violates it.
    """

    def __init__(
        self,
        *,
        text: str = DEFAULT_MOCK_TEXT,
        usage: TokenUsage | None = DEFAULT_MOCK_USAGE,
        model: str = DEFAULT_MOCK_MODEL,
        finish_reason: FinishReason = "stop",
        latency_ms: float = 0.0,
        error: ProviderError | None = None,
        output_schema: bool = False,
    ) -> None:
        if error is not None and not isinstance(error, ProviderError):
            raise TypeError("error must be a ProviderError")
        # Validated once here, so a bad configuration fails at construction.
        self._response = GenerationResponse(
            text=text,
            model=model,
            provider=MOCK_PROVIDER_ID,
            usage=usage,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
        )
        self._error = error
        self._output_schema = output_schema
        self.call_count = 0
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest")
        if request.output_schema is not None and not self._output_schema:
            raise ProviderRequestError(
                "structured output is not supported by this provider",
                provider=MOCK_PROVIDER_ID,
            )
        self.call_count += 1
        self.requests.append(request)
        if self._error is not None:
            raise self._error
        return self._response
