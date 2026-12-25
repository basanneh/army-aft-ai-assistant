"""Provider-independent LLM generation interface (AFT-018).

- :mod:`~backend.llm.models`: validated request and response models.
- :mod:`~backend.llm.providers`: the :class:`LLMProvider` Protocol and the
  common :class:`ProviderError` hierarchy.
- :mod:`~backend.llm.mock`: :class:`MockProvider`, simulated and deterministic,
  for tests and offline development only.

Supported: synchronous, single-response text generation with a separate system
prompt, ``max_tokens`` and ``temperature`` (0-1). Not supported yet:
streaming, tool calling, structured output, multimodal input, retries,
fallback, routing and caching. Real providers arrive in later stories
(Claude: AFT-019; Ollama: AFT-039).
"""

from backend.llm.mock import MockProvider
from backend.llm.models import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    MAX_TEMPERATURE,
    MIN_TEMPERATURE,
    ChatMessage,
    FinishReason,
    GenerationRequest,
    GenerationResponse,
    Role,
    TokenUsage,
)
from backend.llm.providers import (
    LLMProvider,
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)

__all__ = [
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_TEMPERATURE",
    "MAX_TEMPERATURE",
    "MIN_TEMPERATURE",
    "ChatMessage",
    "FinishReason",
    "GenerationRequest",
    "GenerationResponse",
    "LLMProvider",
    "MockProvider",
    "ProviderAuthenticationError",
    "ProviderConfigurationError",
    "ProviderError",
    "ProviderRateLimitError",
    "ProviderResponseError",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "Role",
    "TokenUsage",
]
