"""Provider-independent LLM generation interface (AFT-018).

- :mod:`~backend.llm.models`: validated request and response models.
- :mod:`~backend.llm.providers`: the :class:`LLMProvider` Protocol and the
  common :class:`ProviderError` hierarchy.
- :mod:`~backend.llm.mock`: :class:`MockProvider`, simulated and deterministic,
  for tests and offline development only.
- :mod:`~backend.llm.claude`: :class:`ClaudeProvider`, synchronous generation
  with the Anthropic Messages API (AFT-019). Standalone generation, not RAG.

Supported: synchronous, single-response text generation with a separate system
prompt, ``max_tokens`` and ``temperature`` (0-1), and an optional JSON output
schema for providers and models that can enforce one (AFT-040). Not supported
yet: streaming, tool calling, multimodal input, retries, fallback, routing and
caching. Ollama follows in AFT-039.
"""

from backend.llm.claude import (
    CLAUDE_MODELS,
    DEFAULT_CLAUDE_MODEL,
    ClaudeModelCapabilities,
    ClaudeProvider,
)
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
    ProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)

__all__ = [
    "CLAUDE_MODELS",
    "DEFAULT_CLAUDE_MODEL",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_TEMPERATURE",
    "MAX_TEMPERATURE",
    "MIN_TEMPERATURE",
    "ChatMessage",
    "ClaudeModelCapabilities",
    "ClaudeProvider",
    "FinishReason",
    "GenerationRequest",
    "GenerationResponse",
    "LLMProvider",
    "MockProvider",
    "ProviderAuthenticationError",
    "ProviderConfigurationError",
    "ProviderError",
    "ProviderRateLimitError",
    "ProviderRequestError",
    "ProviderResponseError",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "Role",
    "TokenUsage",
]
