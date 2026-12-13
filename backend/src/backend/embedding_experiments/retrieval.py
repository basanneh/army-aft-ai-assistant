"""Embedding validation, compatibility, exact search and metrics (AFT-010).

Pure NumPy: no model library is imported. A document collection carries a
fingerprint of everything that makes its vectors comparable; a query vector
carries the model part of it, and search refuses a query from any other
model configuration.
"""

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.ingestion.cleaning import read_bounded_bytes

NORM_TOLERANCE = 1e-5
TOP_K = 5


class EmbeddingValidationError(ValueError):
    """Vectors have the wrong shape, dtype, values or norm."""


class IncompatibleEmbeddingsError(ValueError):
    """A query and a collection come from different model configurations."""


class QuerySetError(ValueError):
    """The evaluation query set or its labels are invalid."""


def ids_fingerprint(chunk_ids: Sequence[str]) -> str:
    """SHA-256 of the ordered chunk ids: detects reordering, loss or addition."""
    return hashlib.sha256("\n".join(chunk_ids).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ModelSignature:
    """What must match between a query vector and a document collection."""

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
class CollectionFingerprint:
    """Everything that defines a document embedding collection."""

    model: ModelSignature
    input_mode: str
    normalization_version: str
    checkpoint_sha256: str
    chunk_ids_sha256: str
    chunks: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_vectors(vectors: Any, rows: int, dimensions: int) -> np.ndarray:
    """Check a document embedding matrix: shape, dtype, finite, unit norm.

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
class Collection:
    """Validated document vectors aligned with their chunk and section ids."""

    fingerprint: CollectionFingerprint
    vectors: np.ndarray
    chunk_ids: tuple[str, ...]
    section_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        fp = self.fingerprint
        if not len(self.chunk_ids) == len(self.section_ids) == fp.chunks:
            raise EmbeddingValidationError("chunk and section ids are not aligned")
        if ids_fingerprint(self.chunk_ids) != fp.chunk_ids_sha256:
            raise EmbeddingValidationError("chunk id order does not match fingerprint")
        validate_vectors(self.vectors, fp.chunks, fp.model.dimensions)


@dataclass(frozen=True, slots=True)
class QueryVector:
    signature: ModelSignature
    vector: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.vector, np.ndarray) or self.vector.ndim != 1:
            raise EmbeddingValidationError("a query vector must be a 1-D NumPy array")
        validate_vectors(self.vector.reshape(1, -1), 1, self.signature.dimensions)


def search(collection: Collection, query: QueryVector, k: int = TOP_K) -> list[int]:
    """Exact search: indices of the ``k`` highest dot products (= cosine).

    Ties keep chunk order (stable sort), so results are deterministic.

    Raises:
        IncompatibleEmbeddingsError: The query is from another configuration.
    """
    if query.signature != collection.fingerprint.model:
        raise IncompatibleEmbeddingsError(
            "query vector and collection come from different model configurations"
        )
    scores = collection.vectors @ query.vector
    return [int(i) for i in np.argsort(-scores, kind="stable")[:k]]


# --- evaluation ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EvalQuery:
    """One evaluation query and its manually reviewed labels.

    ``evidence_groups``: every group is required for complete evidence; any
    one chunk of a group satisfies it (alternatives). Chunk ids are
    strategy-specific, so a group lists the alternatives of every strategy.
    ``answer_end_offsets``: for some evidence chunks, the character offset in
    the chunk ``text`` where the answer ends (used for visibility under a
    token limit; offsets, not text, so the query set holds no excerpts).
    """

    id: str
    query: str
    category: str
    identity_sections: tuple[str, ...]
    evidence_groups: tuple[tuple[str, ...], ...] = ()
    answer_end_offsets: Mapping[str, int] = field(default_factory=dict)

    @property
    def evidence_chunk_ids(self) -> tuple[str, ...]:
        return tuple(c for group in self.evidence_groups for c in group)

    def groups_for(self, config_id: str) -> tuple[frozenset[str], ...]:
        """Every evidence group, restricted to this chunking configuration.

        Raises:
            QuerySetError: A group has no chunk for ``config_id``. Groups are
                never dropped, so a missing label cannot shrink a denominator
                (``check_labels`` rejects such a checkpoint before any run).
        """
        prefix = f"{config_id}:"
        groups = tuple(
            frozenset(c for c in g if c.startswith(prefix))
            for g in self.evidence_groups
        )
        if any(not g for g in groups):
            raise QuerySetError(
                f"{self.id}: an evidence group has no label for chunker config "
                f"{config_id}"
            )
        return groups


# <config_id>:<section_id>@<start>-<end>, as made by the AFT-008 chunkers.
_CHUNK_ID = re.compile(r"[0-9a-f]{32}:[^\s@:]+@\d+-\d+")


def _text(q: Mapping[str, Any], key: str, where: str) -> str:
    value = q.get(key)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise QuerySetError(f"{where}: {key} must be a non-empty, trimmed string")
    return value


def _strings(value: Any, field_name: str, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise QuerySetError(f"{where}: {field_name} must be a non-empty list")
    for item in value:
        if not isinstance(item, str) or not item.strip() or item != item.strip():
            raise QuerySetError(
                f"{where}: {field_name} must hold non-empty, trimmed strings, "
                f"not {item!r}"
            )
    if len(set(value)) != len(value):
        raise QuerySetError(f"{where}: {field_name} has duplicates")
    return tuple(value)


def _parse_query(q: Any, index: int) -> EvalQuery:
    if not isinstance(q, dict):
        raise QuerySetError(f"query #{index}: must be an object")
    where = f"query #{index}"
    qid = _text(q, "id", where)
    where = qid
    text, category = _text(q, "query", where), _text(q, "category", where)
    sections = _strings(q.get("identity_sections"), "identity_sections", where)
    raw_groups = q.get("evidence_groups", [])
    if not isinstance(raw_groups, list):
        raise QuerySetError(f"{where}: evidence_groups must be a list")
    groups = []
    for n, g in enumerate(raw_groups, 1):
        if not isinstance(g, dict):
            raise QuerySetError(f"{where}: evidence group {n} must be an object")
        if "label" in g and not isinstance(g["label"], str):
            raise QuerySetError(f"{where}: evidence group {n} label must be a string")
        if g.get("chunk_ids") == []:
            raise QuerySetError(f"{where}: empty evidence group {n}")
        ids = _strings(g.get("chunk_ids"), f"evidence group {n} chunk_ids", where)
        bad = [c for c in ids if not _CHUNK_ID.fullmatch(c)]
        if bad:
            raise QuerySetError(f"{where}: malformed chunk ids {bad}")
        groups.append(ids)
    offsets = q.get("answer_end_offsets", {})
    if not isinstance(offsets, dict):
        raise QuerySetError(f"{where}: answer_end_offsets must be an object")
    evidence = {c for g in groups for c in g}
    if set(offsets) - evidence or not all(
        type(v) is int and v > 0
        for v in offsets.values()  # bool is not an offset
    ):
        raise QuerySetError(
            f"{where}: answer offsets must be positive integers, for evidence chunks"
        )
    return EvalQuery(qid, text, category, sections, tuple(groups), dict(offsets))


def load_query_set(path: str | Path) -> tuple[tuple[EvalQuery, ...], str, str]:
    """Load the query set; return (queries, version, sha256 of the file).

    Every field is type-checked: lists must be lists (a string is never
    split into characters), ids are non-empty trimmed strings, chunk ids
    have the chunkers' form, and offsets are positive integers (not bools).

    Raises:
        QuerySetError: Malformed, empty, or duplicate ids.
    """
    raw = read_bounded_bytes(path)
    try:
        data = json.loads(raw)
    except ValueError as error:
        raise QuerySetError(f"malformed query set: {error!r}") from None
    if not isinstance(data, dict) or not isinstance(data.get("queries"), list):
        raise QuerySetError("malformed query set: expected an object with queries")
    if not isinstance(data.get("version"), str | int) or isinstance(
        data.get("version"), bool
    ):
        raise QuerySetError("malformed query set: version is missing")
    queries = tuple(_parse_query(q, i) for i, q in enumerate(data["queries"], 1))
    if not queries:
        raise QuerySetError("the query set is empty")
    if len({q.id for q in queries}) != len(queries):
        raise QuerySetError("duplicate query ids")
    return queries, str(data["version"]), hashlib.sha256(raw).hexdigest()


def check_labels(
    queries: Sequence[EvalQuery],
    section_ids: set[str],
    chunk_chars: Mapping[str, int],
    config_id: str,
) -> list[str]:
    """Problems with the labels for one checkpoint (empty list: compatible).

    Identity sections must exist. Evidence chunk ids are strategy-specific
    (they start with the chunker's ``config_id``): **every** evidence group of
    a labelled query must have at least one chunk for this ``config_id``, and
    each such chunk must exist; an answer offset must lie within its chunk
    (``chunk_chars``: id -> text length). A query without evidence groups is
    intentionally unlabelled and is not a problem.
    """
    prefix = f"{config_id}:"
    problems = [
        f"{q.id}: unknown section {s}"
        for q in queries
        for s in q.identity_sections
        if s not in section_ids
    ]
    labelled = [q for q in queries if q.evidence_groups]
    if labelled and not any(
        c.startswith(prefix) for q in labelled for c in q.evidence_chunk_ids
    ):
        problems.append(
            f"no evidence label matches chunker config {config_id}: the checkpoint "
            "is incompatible with this query set"
        )
    else:
        problems += [
            f"{q.id}: evidence group {n} has no label for chunker config {config_id}"
            for q in labelled
            for n, g in enumerate(q.evidence_groups, 1)
            if not any(c.startswith(prefix) for c in g)
        ]
    problems += [
        f"{q.id}: unknown chunk {c}"
        for q in queries
        for c in q.evidence_chunk_ids
        if c.startswith(prefix) and c not in chunk_chars
    ]
    problems += [
        f"{q.id}: offset {n} beyond chunk {c}"
        for q in queries
        for c, n in q.answer_end_offsets.items()
        if c in chunk_chars and n > chunk_chars[c]
    ]
    return problems


def evidence_coverage(
    retrieved_ids: Sequence[str], groups: Sequence[frozenset[str]]
) -> tuple[int, int]:
    """(required evidence groups found among the retrieved ids, groups)."""
    found = set(retrieved_ids)
    return sum(1 for g in groups if g & found), len(groups)


def is_identity_hit(section_id: str, labels: Sequence[str]) -> bool:
    """A chunk is an exercise-identity hit in a labelled section or below it."""
    return any(section_id == s or section_id.startswith(f"{s}/") for s in labels)


def first_rank(retrieved: Sequence[int], relevant: Callable[[int], bool]) -> int | None:
    """1-based rank of the first relevant result, or None."""
    return next((r for r, i in enumerate(retrieved, 1) if relevant(i)), None)


def metrics(ranks: Sequence[int | None]) -> dict[str, Any]:
    """Hit@1/3/5 and MRR@5 over first-relevant ranks (None = not in top 5)."""
    if not ranks:
        return {
            "queries": 0,
            "hit@1": None,
            "hit@3": None,
            "hit@5": None,
            "mrr@5": None,
        }
    n = len(ranks)

    def hit(k: int) -> float:
        return round(sum(1 for r in ranks if r is not None and r <= k) / n, 4)

    mrr = sum(1 / r for r in ranks if r is not None and r <= TOP_K) / n
    return {
        "queries": n,
        "hit@1": hit(1),
        "hit@3": hit(3),
        "hit@5": hit(5),
        "mrr@5": round(mrr, 4),
    }
