"""Persistent chunk and vector storage in PostgreSQL + pgvector (AFT-013).

- :mod:`~backend.vector_store.migrations`: versioned schema in ``aft``.
- :mod:`~backend.vector_store.ingest`: validated, incremental ingestion of
  contextual checkpoints with the AFT-011 embedding service.

Retrieval is not implemented here (AFT-014).
"""

from backend.vector_store.ingest import (
    CHUNKED_SOURCE,
    EMPTY_PREPARED_INPUT,
    STANDALONE,
    IngestionConflictError,
    IngestionDatabaseError,
    IngestionError,
    IngestionReport,
    ingest_checkpoint,
)
from backend.vector_store.migrations import (
    CURRENT_VERSION,
    EMBEDDING_DIMENSIONS,
    MigrationError,
    check_schema,
    migrate,
)

__all__ = [
    "CHUNKED_SOURCE",
    "CURRENT_VERSION",
    "EMBEDDING_DIMENSIONS",
    "EMPTY_PREPARED_INPUT",
    "STANDALONE",
    "IngestionConflictError",
    "IngestionDatabaseError",
    "IngestionError",
    "IngestionReport",
    "MigrationError",
    "check_schema",
    "ingest_checkpoint",
    "migrate",
]
