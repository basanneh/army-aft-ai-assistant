"""Semantic retrieval over stored pgvector embeddings (AFT-014).

- :mod:`~backend.retrieval.models`: request, result and error types.
- :mod:`~backend.retrieval.semantic`: :class:`SemanticRetriever`, exact
  cosine-distance search in one explicitly selected collection.

Hybrid search (AFT-016) and reranking (AFT-017) are not implemented.
"""

from backend.retrieval.models import (
    DEFAULT_TOP_K,
    MAX_TOP_K,
    CollectionNotFoundError,
    IncompatibleEmbeddingSpaceError,
    IncompleteCollectionError,
    InvalidRetrievalRequestError,
    RetrievalCollection,
    RetrievalDatabaseError,
    RetrievalError,
    RetrievalRequest,
    RetrievalResponse,
    RetrievalTimings,
    RetrievedChunk,
)
from backend.retrieval.semantic import SemanticRetriever

__all__ = [
    "DEFAULT_TOP_K",
    "MAX_TOP_K",
    "CollectionNotFoundError",
    "IncompatibleEmbeddingSpaceError",
    "IncompleteCollectionError",
    "InvalidRetrievalRequestError",
    "RetrievalCollection",
    "RetrievalDatabaseError",
    "RetrievalError",
    "RetrievalRequest",
    "RetrievalResponse",
    "RetrievalTimings",
    "RetrievedChunk",
    "SemanticRetriever",
]
