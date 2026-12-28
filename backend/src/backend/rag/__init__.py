"""Grounded RAG answer generation (AFT-022).

- :mod:`~backend.rag.service`: :class:`RagService`, which coordinates
  semantic retrieval, AFT-021 context assembly, AFT-020 prompt building and
  one injected AFT-018 provider.
- :mod:`~backend.rag.models`: :class:`RagOptions`, :class:`RagTimings`,
  :class:`RagResult` and the statuses.

A status records what the pipeline did. It is not a measure of answer
quality: groundedness, correctness and citations are not verified here.
"""

from backend.rag.models import (
    CONTEXT_BUDGET_EXHAUSTED_ANSWER,
    INSUFFICIENT_EVIDENCE_ANSWER,
    NOT_GENERATED,
    STATUSES,
    InvalidRagOptionsError,
    RagError,
    RagOptions,
    RagResult,
    RagStatus,
    RagTimings,
)
from backend.rag.service import RagService, Retriever

__all__ = [
    "CONTEXT_BUDGET_EXHAUSTED_ANSWER",
    "INSUFFICIENT_EVIDENCE_ANSWER",
    "NOT_GENERATED",
    "STATUSES",
    "InvalidRagOptionsError",
    "RagError",
    "RagOptions",
    "RagResult",
    "RagService",
    "RagStatus",
    "RagTimings",
    "Retriever",
]
