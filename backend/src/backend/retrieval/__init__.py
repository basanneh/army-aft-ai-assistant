"""Retrieval over stored chunks (AFT-014, AFT-016, AFT-017).

- :mod:`~backend.retrieval.models`: request, result and error types.
- :mod:`~backend.retrieval.semantic`: :class:`SemanticRetriever`, exact
  cosine-distance search in one explicitly selected collection.
- :mod:`~backend.retrieval.lexical`: :class:`LexicalRetriever`, PostgreSQL
  full-text search (``ts_rank_cd``; not BM25) over the original chunk text.
- :mod:`~backend.retrieval.fusion`: pure Reciprocal Rank Fusion.
- :mod:`~backend.retrieval.hybrid`: :class:`HybridRetriever`, both methods in
  one snapshot, fused by RRF.

- :mod:`~backend.retrieval.reranking`: :class:`RerankingService`, a pinned
  cross-encoder that rescores query-passage pairs (relevance logits, not
  probabilities).
- :mod:`~backend.retrieval.reranked`: :class:`RerankedRetriever`, an
  existing semantic or hybrid retriever followed by reranking. Optional:
  semantic retrieval without reranking stays the default.
"""

from backend.retrieval.bm25 import Bm25Retriever
from backend.retrieval.fusion import FusedItem, reciprocal_rank_fusion
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.lexical import LexicalRetriever
from backend.retrieval.models import (
    BM25,
    DEFAULT_CANDIDATE_K,
    DEFAULT_HYBRID_TOP_K,
    DEFAULT_RANK_CONSTANT,
    DEFAULT_TOP_K,
    MAX_QUERY_CHARS,
    MAX_TOP_K,
    TS_RANK_CD,
    ChunkSource,
    CollectionNotFoundError,
    HybridChunk,
    HybridRequest,
    HybridResponse,
    IncompatibleEmbeddingSpaceError,
    IncompleteCollectionError,
    InvalidRetrievalRequestError,
    LexicalChunk,
    LexicalCollection,
    LexicalIndexError,
    LexicalRequest,
    LexicalResponse,
    RetrievalCollection,
    RetrievalDatabaseError,
    RetrievalError,
    RetrievalRequest,
    RetrievalResponse,
    RetrievalTimings,
    RetrievedChunk,
)
from backend.retrieval.reranked import (
    RerankedResponse,
    RerankedRetriever,
    RerankedTimings,
)
from backend.retrieval.reranking import (
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANKER,
    RerankCandidate,
    RerankedChunk,
    Reranker,
    RerankerConfigError,
    RerankerSpec,
    RerankingError,
    RerankingService,
    RerankInputError,
    RerankResult,
    RerankScoreError,
    RerankTimings,
    RerankTokenLimitError,
)
from backend.retrieval.semantic import SemanticRetriever

__all__ = [
    "BM25",
    "TS_RANK_CD",
    "Bm25Retriever",
    "LexicalIndexError",
    "DEFAULT_CANDIDATE_K",
    "DEFAULT_HYBRID_TOP_K",
    "DEFAULT_RANK_CONSTANT",
    "DEFAULT_TOP_K",
    "MAX_QUERY_CHARS",
    "MAX_TOP_K",
    "ChunkSource",
    "FusedItem",
    "HybridChunk",
    "HybridRequest",
    "HybridResponse",
    "HybridRetriever",
    "LexicalChunk",
    "LexicalCollection",
    "LexicalRequest",
    "LexicalResponse",
    "LexicalRetriever",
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
    "DEFAULT_RERANK_BATCH_SIZE",
    "DEFAULT_RERANKER",
    "RerankCandidate",
    "RerankResult",
    "RerankScoreError",
    "RerankTimings",
    "RerankTokenLimitError",
    "RerankedChunk",
    "RerankedResponse",
    "RerankedRetriever",
    "RerankedTimings",
    "Reranker",
    "RerankerConfigError",
    "RerankerSpec",
    "RerankInputError",
    "RerankingError",
    "RerankingService",
    "reciprocal_rank_fusion",
]
