"""Persistent, incremental vector ingestion of contextual checkpoints (AFT-013).

One run ingests one contextual checkpoint (schema 2.5, AFT-009) into the
tables of :mod:`backend.vector_store.migrations`:

1. **Validate** (no model, no database). The checkpoint's bytes are read once
   and hashed; ``ContextualDocument.from_dict`` validates them standalone
   (structure, rebuilt embedding texts, classes, statistics). Trusted
   verification (``verify_contextual_against_source``) re-derives the whole
   document from the chunked checkpoint it names; it is required unless the
   caller explicitly allows a standalone-only run. The edition must have a
   real identity (no ``@unknown``) and a PDF fingerprint.
2. **Prepare.** ``document_input`` (AFT-011) re-checks every chunk's hashes
   and template and returns the exact model input; its SHA-256 is the
   *prepared-input hash*. A chunk whose prepared input is empty or whitespace
   only is stored as excluded (``empty_prepared_input``), never skipped
   silently; no other chunk is excluded (filtering is AFT-015). Every
   eligible chunk's token count comes from ``EmbeddingService.count_tokens``
   (prompt and special tokens included); any over the limit fails the run
   before inference: nothing is truncated.
3. **Compare** with the database (read transaction). Existing rows must
   equal the expected rows field by field; a chunk set is bound to one
   checkpoint hash, and rows that are not in the checkpoint are conflicts.
   Conflicts are reported by identifier and field name only.
4. **Embed** only eligible chunks without a vector in this embedding space,
   outside any transaction, and validate the vectors again.
5. **Write** in one transaction: ``INSERT ... ON CONFLICT DO NOTHING`` for
   every row, then re-read and compare *every* row of the chunk set (the
   ones relied on for skipping and the ones just inserted). A concurrent run
   that wrote different data makes this run fail and roll back. Committed
   rows are never updated or deleted; the only update is upgrading a chunk
   set's verification from ``standalone`` to ``chunked-source`` for the same
   checkpoint bytes.

Edition rows are compared strictly, including all document metadata: several
chunking configurations of one edition are supported when that metadata is
identical, but a re-extracted or renamed PDF whose metadata differs is a
conflict (re-extraction and metadata versioning: AFT-053).

All document content is untrusted data: it is stored, never interpreted, and
never logged. Ingestion is not a prompt-injection defense.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from psycopg.types.json import Jsonb

from backend.embeddings import (
    DOCUMENT_INPUT,
    NORMALIZATION_VERSION,
    EmbeddingService,
    document_input,
    validate_vectors,
)
from backend.ingestion.chunking_strategies import CHUNKING_RULES_VERSION, config_id
from backend.ingestion.cleaning import read_bounded_bytes
from backend.ingestion.contextual import (
    ContextualChunk,
    ContextualDocument,
    verify_contextual_against_source,
)
from backend.ingestion.metadata import document_to_dict
from backend.ingestion.pdf_extractor import parse_checkpoint_json
from backend.ingestion.schema import (
    CONTEXTUAL_RULES_VERSION,
    EMBEDDING_TEXT_TEMPLATE,
    bounded_text,
)
from backend.vector_store.migrations import EMBEDDING_DIMENSIONS, check_schema

logger = logging.getLogger(__name__)

EMPTY_PREPARED_INPUT = "empty_prepared_input"
STANDALONE = "standalone"
CHUNKED_SOURCE = "chunked-source"

_HEX = frozenset("0123456789abcdef")


class IngestionError(RuntimeError):
    """The checkpoint cannot be ingested (identity, budget or contract)."""


class IngestionConflictError(IngestionError):
    """Stored rows differ from what this checkpoint would store."""


class IngestionDatabaseError(IngestionError):
    """A database error, reduced to its class, SQLSTATE and constraint."""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX


# ---------------------------------------------------------------------------
# Preparation (no database)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreparedChunk:
    chunk: ContextualChunk
    prepared_input_sha256: str
    eligible: bool
    exclusion_reason: str | None
    tokens: int | None
    """Model tokens of the prepared input (eligible chunks only)."""


@dataclass(frozen=True)
class PreparedCheckpoint:
    document: ContextualDocument
    checkpoint_sha256: str
    verification: str
    chunks: tuple[PreparedChunk, ...]
    space_fingerprint: str
    space: Mapping[str, Any]

    @property
    def edition_id(self) -> str:
        return self.document.document.edition_id


def load_checkpoint(
    path: str | Path,
    *,
    chunked_source: str | Path | None = None,
    allow_unverified: bool = False,
) -> tuple[ContextualDocument, str, str]:
    """Read, hash and validate a contextual checkpoint; returns
    ``(document, checkpoint_sha256, verification)``.

    Raises:
        IngestionError: Neither ``chunked_source`` nor ``allow_unverified``.
        OSError, InvalidExtractionFileError: Unreadable or invalid checkpoint.
        SourceMismatchError: ``chunked_source`` is not the checkpoint's source.
    """
    if chunked_source is None and not allow_unverified:
        raise IngestionError(
            "trusted verification needs the chunked checkpoint (--chunked); "
            "pass --unverified to ingest with standalone validation only"
        )
    raw = read_bounded_bytes(Path(path))
    checkpoint_sha256 = hashlib.sha256(raw).hexdigest()
    document = ContextualDocument.from_dict(parse_checkpoint_json(raw, str(path)))
    if chunked_source is None:
        return document, checkpoint_sha256, STANDALONE
    verify_contextual_against_source(document, chunked_source)
    return document, checkpoint_sha256, CHUNKED_SOURCE


def _check_identity(document: ContextualDocument) -> None:
    meta = document.document
    if meta.edition_id == f"{meta.document_id}@unknown":
        raise IngestionError(
            f"{meta.edition_id}: the edition is unresolved (no publication date "
            "or fingerprint); refusing to store it"
        )
    fingerprint = meta.source_fingerprint
    if fingerprint is None or not _is_hex64(fingerprint.sha256):
        raise IngestionError(f"{meta.edition_id}: the source PDF has no fingerprint")
    if not _is_hex64(document.source.sha256):
        raise IngestionError(f"{meta.edition_id}: invalid chunked-source SHA-256")
    if not document.chunks:
        raise IngestionError(f"{meta.edition_id}: the checkpoint has no chunks")


def _nul_locations(value: Any, path: str) -> Iterator[str]:
    """Locations of NUL characters in a value to be stored (keys included)."""
    if isinstance(value, str):
        if "\x00" in value:
            yield path
    elif isinstance(value, Mapping):
        for key, item in value.items():
            name = f"{path}.{bounded_text(str(key), 40)}"
            if "\x00" in str(key):
                yield f"{name} (key)"
            yield from _nul_locations(item, name)
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            yield from _nul_locations(item, f"{path}[{index}]")


def check_storable(document: ContextualDocument) -> None:
    """Refuse NUL characters, which PostgreSQL text and jsonb cannot store.

    Checks every string that would be persisted (document metadata, chunking
    configuration and each chunk's fields, nested keys and values), before
    the model runs. Nothing is removed or repaired; the error names locations
    only (chunks by ordinal), never the text.

    Raises:
        IngestionError: At least one NUL character.
    """
    found = [
        *_nul_locations(document_to_dict(document.document), "document"),
        *_nul_locations(document.config.to_dict(), "chunker.config"),
    ]
    for chunk in document.chunks:
        row = _chunk_row(PreparedChunk(chunk, "0" * 64, True, None, None))
        found += _nul_locations(row, f"chunks[{chunk.ordinal}]")
    if found:
        raise IngestionError(
            f"{len(found)} value(s) contain a NUL character, which PostgreSQL "
            f"cannot store; nothing was embedded: {', '.join(found[:20])}"
            + (" ..." if len(found) > 20 else "")
        )


def _check_service(service: EmbeddingService) -> None:
    """The schema stores one input contract and one vector width."""
    space = service.space
    if service.dimensions != EMBEDDING_DIMENSIONS:
        raise IngestionError(
            f"the model produces {service.dimensions}-dimensional vectors; the "
            f"schema stores {EMBEDDING_DIMENSIONS}"
        )
    if (space.document_input, space.normalization_version) != (
        DOCUMENT_INPUT,
        NORMALIZATION_VERSION,
    ):
        raise IngestionError(
            "the embedding space uses an input preparation the schema does not "
            f"represent ({space.document_input}, v{space.normalization_version})"
        )


def prepare_checkpoint(
    document: ContextualDocument,
    checkpoint_sha256: str,
    verification: str,
    service: EmbeddingService,
) -> PreparedCheckpoint:
    """Prepare every chunk and check the token budget; no inference.

    Raises:
        IngestionError: Identity, contract or token-budget failure.
        EmbeddingInputError: A chunk's hashes or template do not match.
    """
    _check_identity(document)
    check_storable(document)
    _check_service(service)
    prepared: list[PreparedChunk] = []
    over: list[str] = []
    for chunk in document.chunks:
        text = document_input(chunk)  # raises on hash/template mismatch
        digest = _sha256(text)
        if not text.strip():
            prepared.append(
                PreparedChunk(chunk, digest, False, EMPTY_PREPARED_INPUT, None)
            )
            continue
        tokens = service.count_tokens(text, kind="document")
        if tokens > service.seq_len:
            over.append(f"{chunk.chunk_id} ({tokens})")
        prepared.append(PreparedChunk(chunk, digest, True, None, tokens))
    if over:
        raise IngestionError(
            f"{len(over)} chunk(s) exceed the {service.seq_len}-token limit and "
            f"would be truncated; nothing was embedded: {', '.join(over[:20])}"
            + (" ..." if len(over) > 20 else "")
        )
    return PreparedCheckpoint(
        document=document,
        checkpoint_sha256=checkpoint_sha256,
        verification=verification,
        chunks=tuple(prepared),
        space_fingerprint=service.fingerprint,
        space=service.space.to_dict(),
    )


def embed_chunks(
    service: EmbeddingService, prepared: Sequence[PreparedChunk], fingerprint: str
) -> np.ndarray:
    """Embed eligible chunks; returns validated rows in input order."""
    if any(not p.eligible for p in prepared):
        raise IngestionError("excluded chunks are never embedded")
    if service.fingerprint != fingerprint:
        raise IngestionError("the embedding service changed during ingestion")
    if not prepared:
        return np.empty((0, EMBEDDING_DIMENSIONS), dtype=np.float32)
    vectors = service.embed_chunks([p.chunk for p in prepared])
    return validate_vectors(vectors, len(prepared), EMBEDDING_DIMENSIONS)


# ---------------------------------------------------------------------------
# Expected rows
# ---------------------------------------------------------------------------

_SPACE_COLUMNS = (
    "fingerprint",
    "schema_version",
    "model_id",
    "revision",
    "dimensions",
    "document_input",
    "normalization_version",
    "space",
)
_EDITION_COLUMNS = (
    "edition_id",
    "document_id",
    "source_pdf_sha256",
    "pdf_fingerprint_verified",
    "pdf_fingerprint_basis",
    "filename",
    "title",
    "publication_number",
    "publication_date",
    "total_pages",
    "metadata",
)
_SET_KEY = (
    "edition_id",
    "chunking_config_id",
    "chunking_rules_version",
    "contextual_rules_version",
    "embedding_text_template",
)
_SET_COLUMNS = (
    *_SET_KEY,
    "chunking_config",
    "checkpoint_sha256",
    "chunked_source_sha256",
    "chunk_count",
)
_CHUNK_COLUMNS = (
    "chunk_id",
    "ordinal",
    "section_id",
    "chunk_index",
    "start_offset",
    "end_offset",
    "text",
    "text_sha256",
    "embedding_text_sha256",
    "prepared_input_sha256",
    "document_input",
    "normalization_version",
    "pages",
    "page_labels",
    "source_spans",
    "chapter_number",
    "chapter_title",
    "heading_path",
    "contextual_heading_path",
    "parent_section_id",
    "depth",
    "kind",
    "drill_group_id",
    "region",
    "region_kind",
    "content_class",
    "heading_only",
    "whitespace_only",
    "damaged",
    "eligible",
    "exclusion_reason",
)
_JSON_COLUMNS = frozenset(
    {"space", "metadata", "chunking_config", "page_labels", "source_spans"}
)


def _space_row(p: PreparedCheckpoint) -> dict[str, Any]:
    space = p.space
    return {
        "fingerprint": p.space_fingerprint,
        "schema_version": space["schema"],
        "model_id": space["model_id"],
        "revision": space["revision"],
        "dimensions": space["dimensions"],
        "document_input": space["document_input"],
        "normalization_version": space["normalization_version"],
        "space": dict(space),
    }


def _edition_row(p: PreparedCheckpoint) -> dict[str, Any]:
    meta = p.document.document
    fingerprint = meta.source_fingerprint
    assert fingerprint is not None  # _check_identity
    return {
        "edition_id": meta.edition_id,
        "document_id": meta.document_id,
        "source_pdf_sha256": fingerprint.sha256,
        "pdf_fingerprint_verified": fingerprint.verified,
        "pdf_fingerprint_basis": fingerprint.basis,
        "filename": meta.filename,
        "title": meta.title,
        "publication_number": meta.publication_number,
        "publication_date": None
        if meta.publication_date is None
        else meta.publication_date.value,
        "total_pages": meta.total_pages,
        "metadata": document_to_dict(meta),
    }


def _set_row(p: PreparedCheckpoint) -> dict[str, Any]:
    config = p.document.config.to_dict()
    return {
        "edition_id": p.edition_id,
        "chunking_config_id": config_id(config),
        "chunking_rules_version": CHUNKING_RULES_VERSION,
        "contextual_rules_version": CONTEXTUAL_RULES_VERSION,
        "embedding_text_template": EMBEDDING_TEXT_TEMPLATE,
        "chunking_config": config,
        "checkpoint_sha256": p.checkpoint_sha256,
        "chunked_source_sha256": p.document.source.sha256,
        "chunk_count": len(p.chunks),
    }


def _chunk_row(prepared: PreparedChunk) -> dict[str, Any]:
    c = prepared.chunk
    return {
        "chunk_id": c.chunk_id,
        "ordinal": c.ordinal,
        "section_id": c.section_id,
        "chunk_index": c.index,
        "start_offset": c.start,
        "end_offset": c.end,
        "text": c.text,
        "text_sha256": c.text_sha256,
        "embedding_text_sha256": c.embedding_text_sha256,
        "prepared_input_sha256": prepared.prepared_input_sha256,
        "document_input": DOCUMENT_INPUT,
        "normalization_version": NORMALIZATION_VERSION,
        "pages": list(c.pages),
        "page_labels": [
            {"page_number": label.page_number, "label": label.label}
            for label in c.page_labels
        ],
        "source_spans": [
            {"page_number": s.page_number, "start": s.start, "end": s.end}
            for s in c.source_spans
        ],
        "chapter_number": None if c.chapter is None else c.chapter.number,
        "chapter_title": None if c.chapter is None else c.chapter.title,
        "heading_path": list(c.heading_path),
        "contextual_heading_path": list(c.contextual_heading_path),
        "parent_section_id": c.parent_section_id,
        "depth": c.depth,
        "kind": c.kind,
        "drill_group_id": c.drill_group_id,
        "region": c.region,
        "region_kind": c.region_kind,
        "content_class": c.content_class,
        "heading_only": c.heading_only,
        "whitespace_only": c.whitespace_only,
        "damaged": c.damaged,
        "eligible": prepared.eligible,
        "exclusion_reason": prepared.exclusion_reason,
    }


def _vector_literal(vector: np.ndarray) -> str:
    # float32 -> float64 is exact and repr() is shortest round-trip, so
    # pgvector's float4 parse gives back the identical float32 values.
    return "[" + ",".join(repr(v) for v in vector.astype(np.float64).tolist()) + "]"


# ---------------------------------------------------------------------------
# Database access
# ---------------------------------------------------------------------------


@contextmanager
def _sanitized(
    error_type: type[Exception] = IngestionDatabaseError,
) -> Iterator[None]:
    """Database errors without DETAIL, parameters or row contents.

    Raises ``error_type`` (retrieval passes its own) with only the error
    class, SQLSTATE and constraint name.
    """
    try:
        yield
    except psycopg.Error as error:
        diag = getattr(error, "diag", None)
        constraint = getattr(diag, "constraint_name", None)
        where = f", constraint {constraint}" if constraint else ""
        raise error_type(
            f"database error {type(error).__name__} "
            f"(SQLSTATE {getattr(error, 'sqlstate', None)}{where})"
        ) from None


def _select(
    cur: psycopg.Cursor, columns: Sequence[str], sql: str, params: Any
) -> list[dict[str, Any]]:
    cur.execute(sql.format(columns=", ".join(columns)), params)
    return [dict(zip(columns, row, strict=True)) for row in cur.fetchall()]


@dataclass
class _State:
    space: dict[str, Any] | None = None
    edition: dict[str, Any] | None = None
    chunk_set: dict[str, Any] | None = None
    chunk_set_id: int | None = None
    verification: str | None = None
    chunks: dict[str, dict[str, Any]] = field(default_factory=dict)
    embedded: dict[str, str] = field(default_factory=dict)
    """chunk_id -> prepared_input_sha256 of its vector in this space."""
    pdf_editions: list[str] = field(default_factory=list)
    """Editions stored with this checkpoint's PDF fingerprint."""
    checkpoint_sets: list[dict[str, Any]] = field(default_factory=list)
    """Chunk sets (id and identity) stored with this checkpoint's hash."""


def _read_state(cur: psycopg.Cursor, p: PreparedCheckpoint) -> _State:
    state = _State()
    rows = _select(
        cur, _SPACE_COLUMNS,
        "SELECT {columns} FROM aft.embedding_spaces WHERE fingerprint = %s",
        (p.space_fingerprint,),
    )  # fmt: skip
    state.space = rows[0] if rows else None
    rows = _select(
        cur, _EDITION_COLUMNS,
        "SELECT {columns} FROM aft.document_editions WHERE edition_id = %s",
        (p.edition_id,),
    )  # fmt: skip
    state.edition = rows[0] if rows else None
    fingerprint = p.document.document.source_fingerprint
    cur.execute(
        "SELECT edition_id FROM aft.document_editions WHERE source_pdf_sha256 = %s",
        (fingerprint.sha256 if fingerprint else None,),
    )
    state.pdf_editions = [row[0] for row in cur.fetchall()]
    state.checkpoint_sets = _select(
        cur, ("chunk_set_id", *_SET_KEY),
        "SELECT {columns} FROM aft.chunk_sets WHERE checkpoint_sha256 = %s",
        (p.checkpoint_sha256,),
    )  # fmt: skip
    key = _set_row(p)
    rows = _select(
        cur, ("chunk_set_id", "verification", *_SET_COLUMNS),
        "SELECT {columns} FROM aft.chunk_sets WHERE "
        + " AND ".join(f"{column} = %s" for column in _SET_KEY),
        tuple(key[column] for column in _SET_KEY),
    )  # fmt: skip
    if not rows:
        return state
    row = rows[0]
    state.chunk_set_id = row.pop("chunk_set_id")
    state.verification = row.pop("verification")
    state.chunk_set = row
    for chunk in _select(
        cur, _CHUNK_COLUMNS,
        "SELECT {columns} FROM aft.chunks WHERE chunk_set_id = %s",
        (state.chunk_set_id,),
    ):  # fmt: skip
        state.chunks[chunk["chunk_id"]] = chunk
    cur.execute(
        "SELECT chunk_id, prepared_input_sha256 FROM aft.chunk_embeddings"
        " WHERE chunk_set_id = %s AND space_fingerprint = %s",
        (state.chunk_set_id, p.space_fingerprint),
    )
    state.embedded = dict(cur.fetchall())
    return state


def _differences(stored: Mapping[str, Any], expected: Mapping[str, Any]) -> list[str]:
    return [column for column in expected if stored.get(column) != expected[column]]


def _conflicts(state: _State, p: PreparedCheckpoint, *, complete: bool) -> list[str]:
    """Every difference between stored and expected rows, by id and field."""
    problems: list[str] = []
    for edition_id in state.pdf_editions:
        if edition_id != p.edition_id:
            problems.append(
                f"the source PDF is already stored as edition {edition_id}, not "
                f"{p.edition_id} (one edition per PDF fingerprint)"
            )
    key = _set_row(p)
    for stored_set in state.checkpoint_sets:
        if d := _differences(stored_set, {k: key[k] for k in _SET_KEY}):
            problems.append(
                f"this checkpoint is already bound to chunk set "
                f"{stored_set['chunk_set_id']} with a different identity ({', '.join(d)})"
            )
    if state.space is not None and (d := _differences(state.space, _space_row(p))):
        problems.append(f"embedding space {p.space_fingerprint[:12]}: {', '.join(d)}")
    if state.edition is not None and (
        d := _differences(state.edition, _edition_row(p))
    ):
        problems.append(f"edition {p.edition_id}: {', '.join(d)}")
    if state.chunk_set is not None and (
        d := _differences(state.chunk_set, _set_row(p))
    ):
        problems.append(
            f"chunk set {state.chunk_set_id} is bound to different checkpoint "
            f"contents ({', '.join(d)})"
        )
    expected = {c.chunk.chunk_id: c for c in p.chunks}
    for chunk_id, stored in sorted(state.chunks.items()):
        if chunk_id not in expected:
            problems.append(f"chunk {chunk_id}: stored but not in this checkpoint")
        elif d := _differences(stored, _chunk_row(expected[chunk_id])):
            problems.append(f"chunk {chunk_id}: {', '.join(d)}")
    for chunk_id, digest in sorted(state.embedded.items()):
        prepared = expected.get(chunk_id)
        if prepared is None or not prepared.eligible:
            problems.append(
                f"vector for {chunk_id}: chunk not eligible in this checkpoint"
            )
        elif digest != prepared.prepared_input_sha256:
            problems.append(f"vector for {chunk_id}: prepared_input_sha256")
    if complete:
        missing = [cid for cid in expected if cid not in state.chunks]
        unembedded = [
            c.chunk.chunk_id
            for c in p.chunks
            if c.eligible and c.chunk.chunk_id not in state.embedded
        ]
        for label, ids in (("chunks", missing), ("vectors", unembedded)):
            if ids:
                problems.append(f"{len(ids)} {label} missing after writing: {ids[:5]}")
        if state.space is None or state.edition is None or state.chunk_set is None:
            problems.append("space, edition or chunk set missing after writing")
    return problems


def _raise_conflicts(problems: list[str]) -> None:
    if problems:
        raise IngestionConflictError(
            f"{len(problems)} conflict(s) with stored data; nothing was changed: "
            + "; ".join(problems[:20])
            + (" ..." if len(problems) > 20 else "")
        )


def _insert(cur: psycopg.Cursor, table: str, rows: Sequence[Mapping[str, Any]]) -> int:
    if not rows:
        return 0
    columns = list(rows[0])
    params = [
        tuple(Jsonb(row[c]) if c in _JSON_COLUMNS else row[c] for c in columns)
        for row in rows
    ]
    cur.executemany(
        f"INSERT INTO aft.{table} ({', '.join(columns)}) VALUES "
        f"({', '.join(['%s'] * len(columns))}) ON CONFLICT DO NOTHING",
        params,
    )
    return cur.rowcount


def _write(
    conn: psycopg.Connection,
    p: PreparedCheckpoint,
    new_chunks: Sequence[PreparedChunk],
    embedded: Sequence[PreparedChunk],
    vectors: np.ndarray,
) -> tuple[_State, int, int, bool]:
    with conn.transaction(), conn.cursor() as cur:
        _insert(cur, "embedding_spaces", [_space_row(p)])
        _insert(cur, "document_editions", [_edition_row(p)])
        # Inserts skipped by another unique constraint (PDF fingerprint,
        # checkpoint hash), possibly from a concurrent run, are conflicts.
        _raise_conflicts(_conflicts(_read_state(cur, p), p, complete=False))
        set_row = _set_row(p)
        trusted = p.verification == CHUNKED_SOURCE
        set_row["verification"] = p.verification
        set_row["verified_chunked_sha256"] = (
            set_row["chunked_source_sha256"] if trusted else None
        )
        _insert(cur, "chunk_sets", [set_row])
        cur.execute(
            "SELECT chunk_set_id FROM aft.chunk_sets WHERE "
            + " AND ".join(f"{column} = %s" for column in _SET_KEY),
            tuple(set_row[column] for column in _SET_KEY),
        )
        row = cur.fetchone()
        if row is None:  # skipped by UNIQUE (checkpoint_sha256), not by the key
            raise IngestionConflictError(
                "this checkpoint is already bound to a chunk set with a different "
                "identity; nothing was changed"
            )
        chunk_set_id = row[0]
        upgraded = False
        if trusted:
            cur.execute(
                "UPDATE aft.chunk_sets SET verification = %s, verified_chunked_sha256 = %s"
                " WHERE chunk_set_id = %s AND verification = %s AND checkpoint_sha256 = %s",
                (CHUNKED_SOURCE, set_row["chunked_source_sha256"], chunk_set_id,
                 STANDALONE, p.checkpoint_sha256),
            )  # fmt: skip
            upgraded = cur.rowcount == 1
        inserted_chunks = _insert(
            cur,
            "chunks",
            [{"chunk_set_id": chunk_set_id, **_chunk_row(c)} for c in new_chunks],
        )
        inserted_vectors = _insert(
            cur,
            "chunk_embeddings",
            [
                {
                    "chunk_set_id": chunk_set_id,
                    "chunk_id": c.chunk.chunk_id,
                    "space_fingerprint": p.space_fingerprint,
                    "prepared_input_sha256": c.prepared_input_sha256,
                    "embedding": _vector_literal(vector),
                }
                for c, vector in zip(embedded, vectors, strict=True)
            ],
        )
        # Recheck everything this run relies on, inserted or pre-existing.
        state = _read_state(cur, p)
        _raise_conflicts(_conflicts(state, p, complete=True))
    return state, inserted_chunks, inserted_vectors, upgraded


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IngestionReport:
    edition_id: str
    document_id: str
    checkpoint_sha256: str
    verification_applied: str
    verification_stored: str
    verification_upgraded: bool
    chunk_set_id: int
    space_fingerprint: str
    total_chunks: int
    eligible_chunks: int
    excluded_chunks: dict[str, str]
    """chunk_id -> exclusion reason."""
    existing_chunks: int
    existing_vectors: int
    embedded_chunks: int
    inserted_chunks: int
    inserted_vectors: int
    seconds: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def ingest_prepared(
    conn: psycopg.Connection, service: EmbeddingService, p: PreparedCheckpoint
) -> tuple[IngestionReport, dict[str, float]]:
    """Compare, embed what is missing, write and recheck (the database part).

    ``conn`` must be an idle connection in autocommit mode: this function runs
    its own explicit transactions (a short read, then the write) and never
    changes the connection's settings or another transaction. Otherwise it
    raises ``IngestionError`` without using the connection.
    """
    if (
        not conn.autocommit
        or conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE
    ):
        raise IngestionError(
            "ingest_prepared needs an idle connection in autocommit mode; it runs "
            "its own transactions (ingest_checkpoint sets this up)"
        )
    seconds: dict[str, float] = {}
    started = time.perf_counter()
    with _sanitized():
        with conn.transaction(), conn.cursor() as cur:
            check_schema(conn)
            state = _read_state(cur, p)
        _raise_conflicts(_conflicts(state, p, complete=False))
    seconds["database_read"] = time.perf_counter() - started

    new_chunks = [c for c in p.chunks if c.chunk.chunk_id not in state.chunks]
    to_embed = [
        c for c in p.chunks if c.eligible and c.chunk.chunk_id not in state.embedded
    ]
    started = time.perf_counter()
    vectors = embed_chunks(service, to_embed, p.space_fingerprint)
    seconds["inference"] = time.perf_counter() - started

    started = time.perf_counter()
    with _sanitized():
        final, inserted_chunks, inserted_vectors, upgraded = _write(
            conn, p, new_chunks, to_embed, vectors
        )
    seconds["database_write"] = time.perf_counter() - started
    excluded = {
        c.chunk.chunk_id: c.exclusion_reason for c in p.chunks if not c.eligible
    }
    report = IngestionReport(
        edition_id=p.edition_id,
        document_id=p.document.document.document_id,
        checkpoint_sha256=p.checkpoint_sha256,
        verification_applied=p.verification,
        verification_stored=final.verification or p.verification,
        verification_upgraded=upgraded,
        chunk_set_id=final.chunk_set_id or 0,
        space_fingerprint=p.space_fingerprint,
        total_chunks=len(p.chunks),
        eligible_chunks=len(p.chunks) - len(excluded),
        excluded_chunks={k: str(v) for k, v in excluded.items()},
        existing_chunks=len(state.chunks),
        existing_vectors=len(state.embedded),
        embedded_chunks=len(to_embed),
        inserted_chunks=inserted_chunks,
        inserted_vectors=inserted_vectors,
        seconds={},
    )
    return report, seconds


def ingest_checkpoint(
    path: str | Path,
    *,
    connect: Callable[[], psycopg.Connection],
    load_service: Callable[[], EmbeddingService],
    chunked_source: str | Path | None = None,
    allow_unverified: bool = False,
) -> IngestionReport:
    """Validate, prepare and ingest one contextual checkpoint.

    ``load_service`` is called once (the model is loaded once per run) and
    ``connect`` once. See the module docstring for the guarantees.
    """
    seconds: dict[str, float] = {}
    started = time.perf_counter()
    document, checkpoint_sha256, verification = load_checkpoint(
        path, chunked_source=chunked_source, allow_unverified=allow_unverified
    )
    _check_identity(document)  # before the model is loaded
    check_storable(document)
    seconds["validation"] = time.perf_counter() - started
    started = time.perf_counter()
    service = load_service()
    seconds["model_load"] = time.perf_counter() - started
    started = time.perf_counter()
    prepared = prepare_checkpoint(document, checkpoint_sha256, verification, service)
    seconds["preparation"] = time.perf_counter() - started
    with connect() as conn:
        conn.autocommit = True  # a new connection owned here: no open transaction
        report, db_seconds = ingest_prepared(conn, service, prepared)
    seconds.update(db_seconds)
    report = IngestionReport(**{**report.to_dict(), "seconds": seconds})
    logger.info(
        "Ingested %s (chunk set %d, space %s): %d chunks, %d excluded, %d existing, "
        "%d embedded, %d chunks and %d vectors inserted, verification %s",
        report.edition_id,
        report.chunk_set_id,
        report.space_fingerprint[:12],
        report.total_chunks,
        len(report.excluded_chunks),
        report.existing_chunks,
        report.embedded_chunks,
        report.inserted_chunks,
        report.inserted_vectors,
        report.verification_stored,
    )
    return report
