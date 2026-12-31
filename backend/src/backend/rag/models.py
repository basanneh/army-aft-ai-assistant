"""Options, timings and results for grounded RAG answers (AFT-022).

Every type here is immutable and checks its own invariants when created.
A status describes what the pipeline did, never whether an answer is
correct, grounded or properly cited: nothing in this story verifies that
(AFT-023 adds citations; AFT-040 evaluates answer quality).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from backend.context import AssembledContext, ContextSource, InvalidContextBudgetError
from backend.llm import (
    DEFAULT_MAX_TOKENS,
    FinishReason,
    GenerationResponse,
    TokenUsage,
)
from backend.prompts import GROUNDED_ANSWER, PromptIdentity
from backend.retrieval import HybridResponse, RetrievalCollection, RetrievalResponse

RagStatus = Literal[
    "generated",
    "incomplete",
    "empty_output",
    "insufficient_evidence",
    "context_budget_exhausted",
]
"""What happened, not how good the answer is.

- ``generated``: the provider finished normally (``stop``) with non-blank text.
- ``incomplete``: the provider stopped early: ``length`` (the output token
  limit) or ``other`` (for example a refusal). The text may be partial or empty.
- ``empty_output``: the provider finished normally but returned only whitespace.
- ``insufficient_evidence``: application-level abstention. Retrieval returned
  no chunks, so no prompt was built and no provider was called.
- ``context_budget_exhausted``: retrieval returned chunks, but not one complete
  chunk fit ``max_context_chars``. This is a configuration outcome, not
  missing evidence: no prompt was built and no provider was called. It must
  not be counted as a correct abstention (AFT-040).
"""

STATUSES: tuple[RagStatus, ...] = (
    "generated",
    "incomplete",
    "empty_output",
    "insufficient_evidence",
    "context_budget_exhausted",
)

NOT_GENERATED: frozenset[RagStatus] = frozenset(
    {"insufficient_evidence", "context_budget_exhausted"}
)
"""Outcomes where no prompt was built and no provider was called."""

INSUFFICIENT_EVIDENCE_ANSWER = "The supplied evidence does not answer this question."
"""The fixed answer when retrieval returned no chunks."""

CONTEXT_BUDGET_EXHAUSTED_ANSWER = (
    "Retrieved evidence could not fit within the configured context budget."
)
"""The fixed answer when retrieved chunks were all excluded by the budget."""


class RagError(Exception):
    """Base class for errors raised by the RAG package itself. Errors from
    retrieval, context assembly, prompts and providers propagate unchanged
    with their own types."""


class InvalidRagOptionsError(RagError, ValueError):
    """A generation option is invalid. The message names the field only."""


@dataclass(frozen=True, slots=True)
class RagOptions:
    """Assembly and generation settings for one answer.

    ``max_context_chars`` is required: it limits the raw assembled evidence
    (AFT-021), not the complete prompt or the model's context window.
    ``prompt_version`` ``None`` means the registry's configured default for
    ``grounded_answer``; an explicit version is never replaced by another.
    It is resolved, and rejected if unknown, before retrieval.

    Raises:
        InvalidContextBudgetError: ``max_context_chars`` is not a positive int.
        InvalidRagOptionsError: ``max_output_tokens`` is not a positive int.
    """

    max_context_chars: int
    max_output_tokens: int = DEFAULT_MAX_TOKENS
    prompt_version: str | None = None

    def __post_init__(self) -> None:
        if type(self.max_context_chars) is not int or self.max_context_chars < 1:
            raise InvalidContextBudgetError(
                "max_context_chars must be a positive integer"
            )
        if type(self.max_output_tokens) is not int or self.max_output_tokens < 1:
            raise InvalidRagOptionsError("max_output_tokens must be a positive integer")


def _is_ms(value: object) -> bool:
    return (
        type(value) in (int, float)
        and math.isfinite(value)  # type: ignore[arg-type]
        and value >= 0  # type: ignore[operator]
    )


@dataclass(frozen=True, slots=True)
class RagTimings:
    """Milliseconds per stage, each measured by the service with
    ``time.perf_counter`` (monotonic).

    ``generation_ms`` is the service's own measurement around the provider
    call. The provider's reported ``GenerationResponse.latency_ms`` is kept
    separately in the result and is never added to it. ``prompt_ms`` and
    ``generation_ms`` are ``None`` when generation was not attempted.
    The retriever's internal breakdown stays in ``RetrievalResponse.timings``.
    """

    retrieval_ms: float
    assembly_ms: float
    prompt_ms: float | None
    generation_ms: float | None
    total_ms: float

    def __post_init__(self) -> None:
        required = (self.retrieval_ms, self.assembly_ms, self.total_ms)
        optional = (self.prompt_ms, self.generation_ms)
        if not all(_is_ms(v) for v in required) or not all(
            v is None or _is_ms(v) for v in optional
        ):
            raise ValueError("timings must be finite, non-negative numbers")
        if (self.prompt_ms is None) != (self.generation_ms is None):
            raise ValueError(
                "prompt and generation timings must both be present or absent"
            )

    @property
    def generation_attempted(self) -> bool:
        return self.generation_ms is not None


def classify(generation: GenerationResponse) -> RagStatus:
    """The status for a completed provider call."""
    if generation.finish_reason != "stop":
        return "incomplete"
    return "generated" if generation.text.strip() else "empty_output"


@dataclass(frozen=True, slots=True)
class RagResult:
    """The complete internal record of one answer.

    It keeps the full retrieval response (ranks, scores, collection identity,
    embedding fingerprint), the assembled context with its source mapping,
    the resolved prompt identity and the provider's original response.
    It is not a public API payload: what is exposed is decided in AFT-024.

    ``answer`` is the provider's text exactly, except for ``empty_output``
    (``""``; the original whitespace stays in ``generation.text``),
    ``insufficient_evidence`` (:data:`INSUFFICIENT_EVIDENCE_ANSWER`) and
    ``context_budget_exhausted`` (:data:`CONTEXT_BUDGET_EXHAUSTED_ANSWER`).
    """

    question: str
    status: RagStatus
    answer: str
    retrieval: RetrievalResponse | HybridResponse
    context: AssembledContext
    prompt: PromptIdentity | None
    generation: GenerationResponse | None
    timings: RagTimings

    def __post_init__(self) -> None:
        if not (
            type(self.question) is str
            and self.question.strip()
            and self.status in STATUSES
            and type(self.answer) is str
            and isinstance(self.retrieval, (RetrievalResponse, HybridResponse))
            and isinstance(self.context, AssembledContext)
            and isinstance(self.timings, RagTimings)
            and self.context.collection is self.retrieval.collection
            and self.context.input_chunks == len(self.retrieval.results)
        ):
            raise ValueError("rag result is inconsistent")
        c = self.context
        if self.status in NOT_GENERATED:
            if self.status == "insufficient_evidence":
                specific = (
                    c.unique_chunks == 0 and self.answer == INSUFFICIENT_EVIDENCE_ANSWER
                )
            else:
                specific = (
                    c.unique_chunks > 0
                    and c.excluded_chunks == c.unique_chunks
                    and self.answer == CONTEXT_BUDGET_EXHAUSTED_ANSWER
                )
            consistent = (
                specific
                and c.is_empty
                and c.included_chunks == 0
                and self.prompt is None
                and self.generation is None
                and not self.timings.generation_attempted
            )
        else:
            consistent = (
                not self.context.is_empty
                and isinstance(self.prompt, PromptIdentity)
                and self.prompt.name == GROUNDED_ANSWER
                and isinstance(self.generation, GenerationResponse)
                and self.timings.generation_attempted
                and self.status == classify(self.generation)
                and self.answer
                == ("" if self.status == "empty_output" else self.generation.text)
            )
        if not consistent:
            raise ValueError(f"rag result is inconsistent for status {self.status!r}")

    @property
    def collection(self) -> RetrievalCollection:
        return self.retrieval.collection

    @property
    def sources(self) -> tuple[ContextSource, ...]:
        """The included sources; an empty tuple for abstention."""
        return self.context.sources

    @property
    def generation_attempted(self) -> bool:
        return self.generation is not None

    @property
    def provider(self) -> str | None:
        return None if self.generation is None else self.generation.provider

    @property
    def model(self) -> str | None:
        """The model the provider reported, not the one configured."""
        return None if self.generation is None else self.generation.model

    @property
    def finish_reason(self) -> FinishReason | None:
        return None if self.generation is None else self.generation.finish_reason

    @property
    def usage(self) -> TokenUsage | None:
        """``None`` when the provider reported no usage or was not called;
        never a measured zero."""
        return None if self.generation is None else self.generation.usage
