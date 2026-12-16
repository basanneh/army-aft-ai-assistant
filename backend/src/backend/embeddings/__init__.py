"""Production embedding service (AFT-011).

Loads one pinned sentence-transformers model (BGE Small by default, the
provisional AFT-010 choice until AFT-015), validates every input and output,
and identifies its embedding space with a fingerprint that later stories
store with every vector.

Importing this package imports NumPy (vector validation and outputs), but no
model library and no PDF library. NumPy is not a ``[project]`` dependency: it
comes from the ``embeddings`` dependency group (or ``dev``), so an environment
built with ``uv sync --no-default-groups`` alone cannot import this package.
sentence-transformers and torch, also in ``embeddings``, are imported only
when a model is loaded.
"""

from backend.embeddings.inputs import (
    DOCUMENT_INPUT,
    NORMALIZATION_VERSION,
    EmbeddingInputError,
    document_input,
    normalize_embedding_text,
)
from backend.embeddings.models import (
    MODELS,
    EmbeddingConfigError,
    ModelLoadError,
    ModelSpec,
    library_versions,
)
from backend.embeddings.service import (
    DEFAULT_MODEL,
    EmbeddingService,
    InputTooLongError,
)
from backend.embeddings.vectors import (
    EmbeddingSpace,
    EmbeddingValidationError,
    validate_vectors,
)

__all__ = [
    "DEFAULT_MODEL",
    "DOCUMENT_INPUT",
    "MODELS",
    "NORMALIZATION_VERSION",
    "EmbeddingConfigError",
    "EmbeddingInputError",
    "EmbeddingService",
    "EmbeddingSpace",
    "EmbeddingValidationError",
    "InputTooLongError",
    "ModelLoadError",
    "ModelSpec",
    "document_input",
    "library_versions",
    "normalize_embedding_text",
    "validate_vectors",
]
