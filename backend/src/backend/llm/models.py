"""Provider-independent generation request and response models (AFT-018).

Every model is strict, frozen and closed:

- ``strict=True``: no coercion. ``"5"`` is not 5, ``True`` is not 1 and
  ``1.5`` is not an integer. One field-level exception:
  ``GenerationRequest.messages`` accepts a tuple or a list (so JSON-decoded
  arrays from ``json.loads`` or FastAPI validate) and always stores a tuple.
  Other collection types (sets, generators, dicts, strings) are rejected, and
  each element is still validated strictly as a ``ChatMessage`` (a nested
  dict under the same rules).
- ``extra="forbid"``: unknown or misspelled fields are errors.
- ``frozen=True``: instances cannot be changed after validation.
- ``allow_inf_nan=False``: NaN and infinity are rejected.
- ``hide_input_in_errors=True``: the rendered ``ValidationError`` message
  omits input values. This is not complete sanitization (structured error
  details can still carry input), so never log raw validation errors or
  request content.

These guarantees hold for normal validated construction (the constructor,
``model_validate``, ``model_validate_json``). Pydantic's explicit bypasses,
such as ``model_construct``, skip validation and can build invalid objects:
do not use them for these models.
"""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    computed_field,
)

DEFAULT_MAX_TOKENS = 512
DEFAULT_TEMPERATURE = 0.0
MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 1.0
"""0-1 is a deliberately supported common subset, not a universal provider limit."""

Role = Literal["user", "assistant"]
FinishReason = Literal["stop", "length", "other"]
"""Normalized finish reasons: ``stop`` (natural end or stop sequence),
``length`` (``max_tokens`` reached) and ``other`` (anything else a provider
reports, such as a refusal or a tool request)."""


def _not_blank(value: str) -> str:
    # Checks only; never strips, so meaningful formatting is preserved.
    if not value.strip():
        raise ValueError("must contain a non-whitespace character")
    return value


NonBlankStr = Annotated[str, AfterValidator(_not_blank)]


def _list_to_tuple(value: object) -> object:
    # Only lists are converted (JSON-decoded arrays arrive as lists). Any other
    # type is passed on unchanged, so strict tuple validation still rejects
    # sets, generators, dicts and strings.
    return tuple(value) if isinstance(value, list) else value


class _Strict(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        hide_input_in_errors=True,
    )


def _json_object_text(value: str) -> str:
    error = False
    try:
        parsed = json.loads(value)
    except (ValueError, RecursionError):
        error = True
    if error or not isinstance(parsed, dict) or not parsed:
        raise ValueError("must be the JSON text of a non-empty object")
    return value


class ChatMessage(_Strict):
    """One conversation turn. System instructions are not messages: use
    :attr:`GenerationRequest.system_prompt`."""

    role: Role
    content: NonBlankStr
    """Stored exactly as given (whitespace, newlines and Markdown kept)."""


class GenerationRequest(_Strict):
    """A provider-independent, synchronous text generation request."""

    messages: Annotated[
        tuple[ChatMessage, ...], BeforeValidator(_list_to_tuple), Field(min_length=1)
    ]
    """Accepts a tuple or a list (JSON-decoded arrays); always stored as a tuple."""
    system_prompt: NonBlankStr | None = None
    max_tokens: PositiveInt = DEFAULT_MAX_TOKENS
    temperature: float = Field(
        default=DEFAULT_TEMPERATURE, ge=MIN_TEMPERATURE, le=MAX_TEMPERATURE
    )
    output_schema: Annotated[str, AfterValidator(_json_object_text)] | None = None
    """Optional JSON Schema, as JSON text, that the response text must follow
    (AFT-040). Text rather than a dict, so the frozen request stays immutable.
    ``None`` (the default) is ordinary text generation, exactly as before.

    A provider or model without schema-constrained output must raise
    :class:`~backend.llm.providers.ProviderRequestError`, never ignore the
    schema. A schema constrains structure only, not whether the content is
    true, and a response that stopped early may not follow it: check
    ``finish_reason``, then parse and validate the text again."""


class TokenUsage(_Strict):
    """Token counts reported by a provider.

    ``total_tokens`` is derived from the two inputs and is included in
    serialization (``model_dump``). It is not an accepted input: passing it is
    rejected as an extra field, so a conflicting total cannot be supplied. As a
    consequence a dumped ``TokenUsage`` must have ``total_tokens`` removed
    before it is validated again.
    """

    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class GenerationResponse(_Strict):
    """A provider-independent generation result.

    ``text`` may be empty (for example when ``max_tokens`` is reached before any
    output). ``usage`` is ``None`` when the provider did not report token
    counts: unavailable usage is never represented as a measured zero.
    """

    text: str
    model: NonBlankStr
    provider: NonBlankStr
    usage: TokenUsage | None
    finish_reason: FinishReason
    latency_ms: float = Field(ge=0)
