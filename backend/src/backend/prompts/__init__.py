"""Versioned prompt templates (AFT-020).

- :mod:`~backend.prompts.templates`: immutable :class:`PromptTemplate`
  definitions and :class:`PromptIdentity`.
- :mod:`~backend.prompts.registry`: :class:`PromptRegistry`, read-only, with
  explicit task-specific default versions.
- :mod:`~backend.prompts.rendering`: strict ``string.Template`` rendering with
  XML escaping of every value.
- :mod:`~backend.prompts.builder`: builds an AFT-018 ``GenerationRequest``
  plus the resolved prompt identity.
- :mod:`~backend.prompts.definitions`: the registered prompts and
  :data:`DEFAULT_PROMPT_REGISTRY`.

Offline and provider-independent: nothing here performs network or database
access.
"""

from backend.prompts.builder import PromptedRequest, build_generation_request
from backend.prompts.definitions import (
    DEFAULT_PROMPT_REGISTRY,
    DEFAULT_VERSIONS,
    GROUNDED_ANSWER,
    QUERY_REWRITING,
)
from backend.prompts.errors import (
    PromptDefinitionError,
    PromptError,
    PromptNotFoundError,
    PromptVariableError,
    PromptVersionError,
)
from backend.prompts.registry import PromptRegistry
from backend.prompts.rendering import RenderedPrompt, render_prompt
from backend.prompts.templates import PromptIdentity, PromptTemplate

__all__ = [
    "DEFAULT_PROMPT_REGISTRY",
    "DEFAULT_VERSIONS",
    "GROUNDED_ANSWER",
    "QUERY_REWRITING",
    "PromptDefinitionError",
    "PromptError",
    "PromptIdentity",
    "PromptNotFoundError",
    "PromptRegistry",
    "PromptTemplate",
    "PromptVariableError",
    "PromptVersionError",
    "PromptedRequest",
    "RenderedPrompt",
    "build_generation_request",
    "render_prompt",
]
