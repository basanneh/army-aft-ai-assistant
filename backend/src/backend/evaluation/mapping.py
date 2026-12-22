"""Collection compatibility and evidence-to-chunk mapping (AFT-015, step 3).

A golden dataset is anchored to cleaned-page offsets of one cleaned
checkpoint. A collection (chunk set) is usable for evaluation only if it was
built from that same text:

1. **Identity** (database): the chunk set's edition, document and source PDF
   SHA-256 equal the golden source's, and its chunking configuration is the
   requested one (resolved by edition, ``config_id`` and rules version, never by
   a hard-coded ``chunk_set_id``).
2. **Provenance chain** (checkpoint files, when supplied): the chunked
   checkpoint's SHA-256 equals the chunk set's ``chunked_source_sha256``; it
   names the segmented checkpoint by SHA-256; that names the cleaned
   checkpoint, whose SHA-256 must equal the golden ``text_basis.sha256``. The
   database does not store the cleaned SHA-256, so without the files this is
   reported as not verified.
3. **Text agreement** (database, always): wherever a chunk overlaps golden
   evidence, the chunk's own text at that place equals the golden text. Chunk
   text is its source-span slices joined by the page separator (plus at most a
   trailing separator); any other shape is an incompatibility.

Mapping records, for every evidence alternative, the eligible chunks that
overlap it and whether their union covers it completely. An essential
requirement with no completely coverable alternative is *evidence missing from
the collection*: that query is reported and excluded from metrics.

Errors carry ids, pages and offsets, never document text.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg

from backend.evaluation.golden import GoldenDataset, SourceDocument
from backend.evaluation.metrics import Interval, alternative_coverage, overlaps, union
from backend.ingestion.chunking_strategies import (
    CHUNKING_RULES_VERSION,
    ChunkingConfig,
    config_id,
)
from backend.ingestion.cleaning import read_bounded_bytes
from backend.ingestion.pdf_extractor import parse_checkpoint_json
from backend.ingestion.schema import PAGE_SEPARATOR
from backend.retrieval.models import RetrievalDatabaseError
from backend.retrieval.semantic import read_only_transaction
from backend.vector_store.ingest import _sanitized


class CollectionCompatibilityError(RuntimeError):
    """The collection cannot be evaluated against this dataset (actionable)."""


@dataclass(frozen=True, slots=True)
class CollectionInfo:
    chunk_set_id: int
    edition_id: str
    document_id: str
    source_pdf_sha256: str
    total_pages: int
    chunking_config_id: str
    chunking_rules_version: str
    chunking_config: Mapping[str, Any]
    contextual_rules_version: str
    embedding_text_template: str
    checkpoint_sha256: str
    chunked_source_sha256: str
    verification: str
    space_fingerprint: str
    chunk_count: int


@dataclass(frozen=True, slots=True)
class CollectionChunk:
    chunk_id: str
    ordinal: int
    eligible: bool
    text: str
    spans: tuple[Interval, ...]


_RESOLVE_SQL = """
SELECT cs.chunk_set_id, cs.edition_id, d.document_id, d.source_pdf_sha256,
       d.total_pages, cs.chunking_config_id, cs.chunking_rules_version,
       cs.chunking_config::text AS chunking_config_json,
       cs.contextual_rules_version, cs.embedding_text_template,
       cs.checkpoint_sha256, cs.chunked_source_sha256, cs.verification,
       cs.chunk_count
FROM aft.chunk_sets cs
JOIN aft.document_editions d ON d.edition_id = cs.edition_id
WHERE cs.edition_id = %(edition_id)s
  AND cs.chunking_config_id = %(config_id)s
  AND cs.chunking_rules_version = %(rules_version)s
  AND EXISTS (SELECT 1 FROM aft.chunk_embeddings e
              WHERE e.chunk_set_id = cs.chunk_set_id
                AND e.space_fingerprint = %(fingerprint)s)
ORDER BY cs.chunk_set_id
"""

_CHUNKS_SQL = """
SELECT chunk_id, ordinal, eligible, text, source_spans::text AS source_spans_json
FROM aft.chunks
WHERE chunk_set_id = %(chunk_set_id)s
ORDER BY ordinal
"""


def resolve_collection(
    conn: psycopg.Connection,
    *,
    edition_id: str,
    chunking: ChunkingConfig,
    space_fingerprint: str,
) -> CollectionInfo:
    """The one chunk set of this edition, chunking configuration and space.

    Raises:
        CollectionCompatibilityError: None or several match.
        RetrievalDatabaseError: A sanitized database error.
    """
    params = {
        "edition_id": edition_id,
        "config_id": config_id(chunking.to_dict()),
        "rules_version": CHUNKING_RULES_VERSION,
        "fingerprint": space_fingerprint,
    }
    with _sanitized(RetrievalDatabaseError), read_only_transaction(conn) as cur:
        cur.execute(_RESOLVE_SQL, params, prepare=False)
        rows = cur.fetchall()
    if not rows:
        raise CollectionCompatibilityError(
            f"no chunk set of {edition_id} with chunking config {params['config_id']} "
            f"(rules {CHUNKING_RULES_VERSION}) has vectors in embedding space "
            f"{space_fingerprint[:12]}: ingest it first (python -m backend.vector_store)"
        )
    if len(rows) > 1:
        ids = ", ".join(str(r["chunk_set_id"]) for r in rows)
        raise CollectionCompatibilityError(
            f"several chunk sets match ({ids}); they differ in contextual rules or "
            "embedding-text template, which evaluation cannot choose for you"
        )
    row = {k: (v.strip() if isinstance(v, str) else v) for k, v in rows[0].items()}
    # JSONB read as text and parsed here: a caller's JSONB loader cannot change it.
    row["chunking_config"] = json.loads(row.pop("chunking_config_json"))
    return CollectionInfo(**row, space_fingerprint=space_fingerprint)


def load_chunks(
    conn: psycopg.Connection, chunk_set_id: int
) -> tuple[CollectionChunk, ...]:
    """Every chunk of the set (eligible or not), in document order."""
    with _sanitized(RetrievalDatabaseError), read_only_transaction(conn) as cur:
        cur.execute(_CHUNKS_SQL, {"chunk_set_id": chunk_set_id}, prepare=False)
        rows = cur.fetchall()
    return tuple(
        CollectionChunk(
            chunk_id=r["chunk_id"],
            ordinal=r["ordinal"],
            eligible=r["eligible"],
            text=r["text"],
            spans=tuple(
                Interval(s["page_number"], s["start"], s["end"])
                for s in json.loads(r["source_spans_json"])
            ),
        )
        for r in rows
    )


# --- compatibility ---------------------------------------------------------------


def golden_source(dataset: GoldenDataset, edition_id: str) -> SourceDocument:
    for source in dataset.sources:
        if source.edition_id == edition_id:
            return source
    raise CollectionCompatibilityError(
        f"the dataset has no source for edition {edition_id}"
    )


def check_identity(
    dataset: GoldenDataset, collection: CollectionInfo
) -> SourceDocument:
    """The collection's edition, document, PDF and page count match the dataset.

    Raises:
        CollectionCompatibilityError: Any mismatch (all are listed).
    """
    source = golden_source(dataset, collection.edition_id)
    expected = (
        ("document_id", source.document_id, collection.document_id),
        ("source_pdf_sha256", source.source_pdf_sha256, collection.source_pdf_sha256),
        ("total_pages", source.total_pages, collection.total_pages),
    )
    problems = [
        f"{name}: dataset {want}, collection {got}"
        for name, want, got in expected
        if want != got
    ]
    if problems:
        raise CollectionCompatibilityError(
            f"chunk set {collection.chunk_set_id} is not the dataset's source: "
            + "; ".join(problems)
        )
    return source


def verify_provenance_chain(
    source: SourceDocument,
    collection: CollectionInfo,
    *,
    chunked_path: str | Path,
    segmented_path: str | Path,
) -> dict[str, str]:
    """Hash chain chunked → segmented → cleaned, ending at the golden text basis.

    Raises:
        CollectionCompatibilityError: A link does not match.
        OSError, InvalidExtractionFileError: A file cannot be read.
    """
    links: dict[str, str] = {}
    chunked_raw = read_bounded_bytes(chunked_path)
    chunked_sha = hashlib.sha256(chunked_raw).hexdigest()
    if chunked_sha != collection.chunked_source_sha256:
        raise CollectionCompatibilityError(
            f"chunked checkpoint SHA-256 {chunked_sha[:12]} is not chunk set "
            f"{collection.chunk_set_id}'s {collection.chunked_source_sha256[:12]}"
        )
    links["chunked"] = chunked_sha
    chunked = parse_checkpoint_json(chunked_raw, Path(chunked_path).name)
    segmented_raw = read_bounded_bytes(segmented_path)
    segmented_sha = hashlib.sha256(segmented_raw).hexdigest()
    if chunked.get("source", {}).get("sha256") != segmented_sha:
        raise CollectionCompatibilityError(
            "the chunked checkpoint was not built from this segmented checkpoint"
        )
    links["segmented"] = segmented_sha
    segmented = parse_checkpoint_json(segmented_raw, Path(segmented_path).name)
    cleaned_sha = segmented.get("source", {}).get("sha256")
    if cleaned_sha != source.text_basis.sha256:
        raise CollectionCompatibilityError(
            f"the collection was built from cleaned checkpoint {str(cleaned_sha)[:12]}, "
            f"but the dataset's evidence refers to {source.text_basis.sha256[:12]}"
        )
    links["cleaned"] = cleaned_sha
    return links


def _span_text_positions(chunk: CollectionChunk) -> list[int]:
    """Start of each source span inside the chunk text.

    Raises:
        CollectionCompatibilityError: The text is not its spans joined by the
            page separator (optionally with one trailing separator).
    """
    positions, cursor = [], 0
    for i, span in enumerate(chunk.spans):
        if i:
            cursor += len(PAGE_SEPARATOR)
        positions.append(cursor)
        cursor += span.end - span.start
    if len(chunk.text) not in (cursor, cursor + len(PAGE_SEPARATOR)):
        raise CollectionCompatibilityError(
            f"chunk {chunk.chunk_id}: text length {len(chunk.text)} does not match its "
            f"source spans ({cursor} characters with separators)"
        )
    return positions


# --- evidence mapping ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AlternativeMapping:
    index: int
    chunk_ids: tuple[str, ...]
    """Eligible chunks overlapping this alternative, in document order."""
    coverable: bool
    """The union of those chunks covers every character of the alternative."""


@dataclass(frozen=True, slots=True)
class RequirementMapping:
    requirement_id: str
    relevance: str
    alternatives: tuple[AlternativeMapping, ...]

    @property
    def resolved(self) -> bool:
        return any(a.coverable for a in self.alternatives)


@dataclass(frozen=True, slots=True)
class EvidenceMap:
    collection: CollectionInfo
    requirements: Mapping[str, tuple[RequirementMapping, ...]]
    """query_id -> requirement mappings."""
    text_checks: int
    """Chunk/evidence overlaps whose text was compared (all equal)."""
    unresolved: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """query_id -> essential requirement ids with no coverable alternative."""


def map_evidence(
    dataset: GoldenDataset,
    collection: CollectionInfo,
    chunks: Sequence[CollectionChunk],
) -> EvidenceMap:
    """Map every evidence alternative to the collection's eligible chunks.

    Raises:
        CollectionCompatibilityError: Chunk text disagrees with golden text
            where they overlap, or a chunk's text does not match its spans.
    """
    eligible = [c for c in chunks if c.eligible]
    positions = {c.chunk_id: _span_text_positions(c) for c in eligible}
    requirements: dict[str, tuple[RequirementMapping, ...]] = {}
    unresolved: dict[str, tuple[str, ...]] = {}
    checks = 0
    for query in dataset.queries:
        mapped = []
        for requirement in query.evidence:
            alternatives = []
            for a, span in enumerate(requirement.alternatives):
                if span.edition_id != collection.edition_id:
                    raise CollectionCompatibilityError(
                        f"{query.query_id} {requirement.requirement_id}: evidence edition "
                        f"{span.edition_id} is not the collection's {collection.edition_id}"
                    )
                hits = []
                for chunk in eligible:
                    touched = False
                    for s, (iv, pos) in enumerate(
                        zip(chunk.spans, positions[chunk.chunk_id], strict=True)
                    ):
                        for seg in span.segments:
                            golden = Interval(seg.page_number, seg.start, seg.end)
                            if not overlaps(iv, golden):
                                continue
                            lo, hi = max(iv.start, seg.start), min(iv.end, seg.end)
                            chunk_part = chunk.text[
                                pos + lo - iv.start : pos + hi - iv.start
                            ]
                            golden_part = seg.text[lo - seg.start : hi - seg.start]
                            checks += 1
                            if chunk_part != golden_part:
                                raise CollectionCompatibilityError(
                                    f"chunk {chunk.chunk_id} span {s} disagrees with "
                                    f"{query.query_id} {requirement.requirement_id} evidence "
                                    f"on page {seg.page_number} [{lo}:{hi}]: the collection "
                                    "was not built from the dataset's text basis"
                                )
                            touched = True
                    if touched:
                        hits.append(chunk)
                covered, total = alternative_coverage(
                    span, union(iv for c in hits for iv in c.spans)
                )
                alternatives.append(
                    AlternativeMapping(
                        index=a,
                        chunk_ids=tuple(c.chunk_id for c in hits),
                        coverable=covered == total,
                    )
                )
            mapped.append(
                RequirementMapping(
                    requirement.requirement_id,
                    requirement.relevance,
                    tuple(alternatives),
                )
            )
        requirements[query.query_id] = tuple(mapped)
        missing = tuple(
            m.requirement_id
            for m in mapped
            if m.relevance == "essential" and not m.resolved
        )
        if missing:
            unresolved[query.query_id] = missing
    return EvidenceMap(collection, requirements, checks, unresolved)
