"""Context assembly (AFT-021): ranked retrieval results to budgeted evidence.

- :mod:`~backend.context.models`: :class:`ContextSource`,
  :class:`AssembledContext` and the :class:`ContextAssemblyError` tree.
- :mod:`~backend.context.assembly`: :func:`assemble_context`.

Pure and offline. The result's ``context`` is passed raw as the AFT-020
``grounded_answer`` ``context`` variable (AFT-020 escapes it once);
``sources`` is the authoritative mapping for citations (AFT-023).
"""

from backend.context.assembly import NOT_RECORDED, SEPARATOR, assemble_context
from backend.context.models import (
    AssembledContext,
    ConflictingDuplicateError,
    ContextAssemblyError,
    ContextSource,
    InvalidContextBudgetError,
    InvalidRetrievalInputError,
    SourceMetadataMismatchError,
)

__all__ = [
    "NOT_RECORDED",
    "SEPARATOR",
    "AssembledContext",
    "ConflictingDuplicateError",
    "ContextAssemblyError",
    "ContextSource",
    "InvalidContextBudgetError",
    "InvalidRetrievalInputError",
    "SourceMetadataMismatchError",
    "assemble_context",
]
