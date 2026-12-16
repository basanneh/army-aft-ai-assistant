"""Vector validation and embedding-space identity (AFT-011).

Pure NumPy and the standard library: no model library is imported.

Two different questions are kept apart:

* **Embedding space** (:class:`EmbeddingSpace`): can this query vector be
  compared with these document vectors? Everything that changes what a vector
  means is part of it: model and revision, module stack, pooling, tokenizer,
  sequence limit, prompts, input preparation, normalization and dtype.
* **Corpus provenance** (checkpoint hash, ordered chunk ids, text hashes): which
  source produced the vectors. It is *not* part of the space; AFT-010 keeps it
  in ``CollectionFingerprint`` and AFT-013 stores it per vector.

Two models with the same dimension are never compatible by dimension alone.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

NORM_TOLERANCE = 1e-5
SPACE_SCHEMA_VERSION = "aft-011-embedding-space/1"


class EmbeddingValidationError(ValueError):
    """Vectors have the wrong shape, dtype, values or norm."""


def validate_vectors(vectors: Any, rows: int, dimensions: int) -> np.ndarray:
    """Check an embedding matrix: shape, dtype, finite, unit norm.

    A zero vector fails the unit-norm check. Nothing is cast or repaired.

    Raises:
        EmbeddingValidationError: Naming the failed check, never any text.
    """
    if not isinstance(vectors, np.ndarray) or vectors.dtype != np.float32:
        raise EmbeddingValidationError("embeddings must be a float32 NumPy array")
    if vectors.shape != (rows, dimensions):
        raise EmbeddingValidationError(
            f"embedding shape {vectors.shape} != expected ({rows}, {dimensions})"
        )
    if not np.isfinite(vectors).all():
        raise EmbeddingValidationError("embeddings contain NaN or infinite values")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=NORM_TOLERANCE):
        bad = int((np.abs(norms - 1.0) > NORM_TOLERANCE).sum())
        raise EmbeddingValidationError(f"{bad} embeddings are not unit length")
    return vectors


@dataclass(frozen=True, slots=True)
class ModelSignature:
    """What must match between a query vector and a document collection.

    The AFT-010 experiment form; :meth:`EmbeddingSpace.model_signature`
    derives it from the production space.
    """

    model_id: str
    revision: str
    seq_len: int
    tokenizer: str
    do_lower_case: bool
    query_prompt: str
    document_prompt: str
    normalize_embeddings: bool
    dimensions: int
    dtype: str


@dataclass(frozen=True, slots=True)
class EmbeddingSpace:
    """Everything that makes two embedding vectors comparable.

    ``pooling`` is the pooling module's configuration as sorted key/value
    pairs (hashable). ``tokenizer_sha256`` hashes the tokenizer's full
    serialized definition (normalizer, pre-tokenizer, vocabulary,
    post-processor), so a different tokenization changes the space even if
    the class and vocabulary size are equal. Library versions are deliberately
    not included: see the README on dependency upgrades.
    """

    model_id: str
    revision: str
    modules: tuple[str, ...]
    pooling: tuple[tuple[str, Any], ...]
    dimensions: int
    dtype: str
    normalize_embeddings: bool
    similarity: str
    seq_len: int
    truncation: str
    max_position_embeddings: int
    tokenizer: str
    tokenizer_sha256: str
    vocab_size: int
    do_lower_case: bool
    truncation_side: str
    padding_side: str
    query_prompt: str
    document_prompt: str
    document_input: str
    normalization_version: str
    schema: str = SPACE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["modules"] = list(self.modules)
        data["pooling"] = dict(self.pooling)
        return data

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON form: the space's identity."""
        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def model_signature(self) -> ModelSignature:
        """The AFT-010 ``ModelSignature`` for the same configuration."""
        return ModelSignature(
            model_id=self.model_id,
            revision=self.revision,
            seq_len=self.seq_len,
            tokenizer=self.tokenizer,
            do_lower_case=self.do_lower_case,
            query_prompt=self.query_prompt,
            document_prompt=self.document_prompt,
            normalize_embeddings=self.normalize_embeddings,
            dimensions=self.dimensions,
            dtype=self.dtype,
        )
