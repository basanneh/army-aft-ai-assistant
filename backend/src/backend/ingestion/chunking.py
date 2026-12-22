"""Deterministic, configurable, section-aware chunking (AFT-008).

Input: a segmented checkpoint (schema 2.3, AFT-007). Output: a separate
chunked checkpoint (schema 2.4). Nothing upstream is modified.

How it works:

1. Every section is chunked **on its own** with one strategy from
   ``chunking_strategies`` (``fixed``, ``sliding`` or ``recursive``), so a
   chunk never contains text from two sections (or regions).
2. A chunk's ``text`` is the exact slice ``section.markdown[start:end]``
   (section-relative Unicode code points, ``end`` exclusive). Nothing is
   stripped, rewritten or removed.
3. Its ``source_spans`` are the page-local pieces of that range, computed from
   the section's spans; page separators (``"\\n\\n"`` between two pages of one
   section) are synthetic and belong to no page. ``pages`` are the chunk's own
   pages; ``sections[].source_pages`` are the parent section's.
4. Whitespace-only sections get no chunks (counted and listed). Heading-only
   sections keep one chunk; downstream code can exclude them by the
   section's ``heading_only`` flag.
5. Chunk boundaries that split a word, a line, a table, a list or a
   paragraph starting with CAUTION/WARNING/DANGER/NOTE are **reported**
   (best effort), never prevented.

Work happens in two phases so limits are checked before text is copied: all
ranges first (chunk count and generated characters bounded), then texts and
page spans (span count bounded); the serialized size is checked before
anything is written.

All document content is untrusted data: it is copied, never executed,
rendered, interpreted or fetched. Chunking is **not** a prompt-injection
defense, and it cannot guarantee that a retrieved chunk carries a complete
safety instruction. Logs contain statistics only.
"""

import dataclasses
import hashlib
import json
import logging
import re
import statistics
import time
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.ingestion.chunking_strategies import (
    CHUNKING_RULES_VERSION,
    ChunkingConfig,
    chunk_ranges,
    config_id,
)
from backend.ingestion.cleaning import check_output_path, read_bounded_bytes
from backend.ingestion.markdown_headings import is_list_item, is_table_row
from backend.ingestion.metadata import (
    Chapter,
    DocumentMetadata,
    PrintedPage,
    SourceMismatchError,
    chapter_from_model,
    chapter_to_dict,
    document_from_model,
    document_to_dict,
    printed_page_from_model,
    printed_page_to_dict,
)
from backend.ingestion.pdf_extractor import parse_checkpoint_json, write_json_atomic
from backend.ingestion.schema import (
    CHUNKED_SCHEMA_VERSION,
    CHUNKER_NAME,
    CHUNKING_WARNING_CODES,
    MAX_CHUNK_SOURCE_SPANS,
    MAX_CHUNKED_OUTPUT_BYTES,
    MAX_CHUNKING_WARNINGS,
    MAX_CHUNKS,
    MAX_GENERATED_CHARS,
    MAX_SKIPPED_SECTION_IDS,
    PAGE_SEPARATOR,
    SEGMENTED_SCHEMA_VERSION,
    InvalidExtractionFileError,
    RegionKind,
    SchemaValidationError,
    SectionKind,
    bounded_text,
    chunk_id,
    chunk_source_spans,
    ordered_pages,
    text_sha256,
    validate_chunked_checkpoint,
)
from backend.ingestion.segmentation import (
    SegmentedDocument,
    SourceSpan,
    _first_difference,
    _freeze,
    _thaw,
)

logger = logging.getLogger(__name__)

_REPLACEMENT = "�"
_JOINERS = frozenset("‌‍︎️")
_SAFETY_WORDS = ("CAUTION", "WARNING", "DANGER", "NOTE")
_LINE_PREFIX_CHARS = 16  # enough to recognize a table row or list marker
_MESSAGES = {
    "combining-mark-split": "chunk ends before a combining mark or joiner "
    "(a user-perceived character is split)",
    "mid-word-split": "chunk ends between two non-whitespace characters",
    "mid-line-split": "chunk ends inside a line",
    "table-split": "chunk ends inside a Markdown table",
    "list-split": "chunk ends inside a list",
    "safety-text-split": "chunk ends inside a paragraph that starts with "
    "CAUTION, WARNING, DANGER or NOTE",
}


class ChunkingLimitError(ValueError):
    """A resource limit (chunks, characters, spans or output size) was exceeded."""


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ChunkingSource:
    """The segmented checkpoint that was chunked."""

    filename: str
    sha256: str
    """SHA-256 of the exact bytes that were parsed and chunked."""
    schema_version: str = SEGMENTED_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class ChunkedPage:
    page_number: int
    printed_page: PrintedPage | None
    chapter: Chapter | None
    region: str | None


@dataclass(frozen=True, slots=True)
class ChunkedSection:
    """A 2.3 section's structure and provenance, without its text."""

    section_id: str
    ordinal: int
    parent_section_id: str | None
    depth: int
    kind: SectionKind
    heading_path: tuple[str, ...]
    region: str
    region_kind: RegionKind
    chapter: Chapter | None
    chars: int
    markdown_sha256: str
    source_spans: tuple[SourceSpan, ...]
    source_pages: tuple[int, ...]
    heading_only: bool
    replacement_characters: int
    chunk_count: int


@dataclass(frozen=True, slots=True)
class ChunkSpan:
    page_number: int
    start: int
    """Inclusive offset in the cleaned page Markdown (Unicode code points)."""
    end: int
    """Exclusive offset in the cleaned page Markdown."""


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    ordinal: int
    section_id: str
    index: int
    start: int
    """Inclusive offset in the section Markdown (Unicode code points)."""
    end: int
    overlap_before: int
    text: str
    text_sha256: str
    pages: tuple[int, ...]
    source_spans: tuple[ChunkSpan, ...]
    whitespace_only: bool
    replacement_characters: int


@dataclass(frozen=True, slots=True)
class ChunkingWarning:
    code: str
    chunk_id: str
    offset: int
    message: str


@dataclass(frozen=True, slots=True)
class ChunkedDocument:
    source: ChunkingSource
    config: ChunkingConfig
    document: DocumentMetadata
    """Document identity and provenance, copied unchanged from the source."""
    pages: tuple[ChunkedPage, ...]
    sections: tuple[ChunkedSection, ...]
    chunks: tuple[Chunk, ...]
    warnings: tuple[ChunkingWarning, ...]
    """At most ``MAX_CHUNKING_WARNINGS``, in document order."""
    stats: Mapping[str, Any]
    """Read-only wire-form statistics (see the README for every unit)."""

    @property
    def config_id(self) -> str:
        return config_id(self.config.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Schema 2.4 wire form."""
        return {
            "schema_version": CHUNKED_SCHEMA_VERSION,
            "source": {
                "filename": self.source.filename,
                "sha256": self.source.sha256,
                "schema_version": self.source.schema_version,
            },
            "chunker": {
                "name": CHUNKER_NAME,
                "rules_version": CHUNKING_RULES_VERSION,
                "config_id": self.config_id,
                "config": self.config.to_dict(),
            },
            "total_pages": len(self.pages),
            "document": document_to_dict(self.document),
            "pages": [
                {
                    "page_number": page.page_number,
                    "printed_page": printed_page_to_dict(page.printed_page),
                    "chapter": chapter_to_dict(page.chapter),
                    "region": page.region,
                }
                for page in self.pages
            ],
            "sections": [_section_to_dict(section) for section in self.sections],
            "chunks": [_chunk_to_dict(chunk) for chunk in self.chunks],
            "warnings": [
                {
                    "code": warning.code,
                    "chunk_id": warning.chunk_id,
                    "offset": warning.offset,
                    "message": warning.message,
                }
                for warning in self.warnings
            ],
            "stats": _thaw(self.stats),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChunkedDocument":
        """Rebuild a chunked document from its wire form (schema 2.4).

        Two checks, both without any outside reference:

        1. ``schema.validate_chunked_checkpoint`` (structure and
           self-consistency);
        2. each section is rebuilt from its chunks and chunked again with the
           stored configuration; the result must equal the file exactly, so
           recursive boundaries, statistics and warnings are consistent.

        Neither proves the text matches the real source (an edit with every
        dependent hash recomputed passes): see ``verify_chunked_against_source``.

        Raises:
            InvalidExtractionFileError: The data is not a valid 2.4 checkpoint.
        """
        return _checked(data, InvalidExtractionFileError)


def _section_to_dict(section: ChunkedSection) -> dict[str, Any]:
    return {
        "section_id": section.section_id,
        "ordinal": section.ordinal,
        "parent_section_id": section.parent_section_id,
        "depth": section.depth,
        "kind": section.kind,
        "heading_path": list(section.heading_path),
        "region": section.region,
        "region_kind": section.region_kind,
        "chapter": chapter_to_dict(section.chapter),
        "chars": section.chars,
        "markdown_sha256": section.markdown_sha256,
        "source_spans": [
            {
                "page_number": span.page_number,
                "start": span.start,
                "end": span.end,
                "offset": span.offset,
            }
            for span in section.source_spans
        ],
        "source_pages": list(section.source_pages),
        "heading_only": section.heading_only,
        "replacement_characters": section.replacement_characters,
        "chunk_count": section.chunk_count,
    }


def _chunk_to_dict(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "ordinal": chunk.ordinal,
        "section_id": chunk.section_id,
        "index": chunk.index,
        "start": chunk.start,
        "end": chunk.end,
        "overlap_before": chunk.overlap_before,
        "text": chunk.text,
        "text_sha256": chunk.text_sha256,
        "pages": list(chunk.pages),
        "source_spans": [
            {"page_number": span.page_number, "start": span.start, "end": span.end}
            for span in chunk.source_spans
        ],
        "whitespace_only": chunk.whitespace_only,
        "replacement_characters": chunk.replacement_characters,
    }


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _SectionInput:
    section: ChunkedSection
    text: str


def chunk_document(
    segmented: SegmentedDocument,
    source: ChunkingSource,
    config: ChunkingConfig,
    *,
    ranges: Callable[[ChunkedSection, str], Iterable[tuple[int, int]]] | None = None,
    identifier: str | None = None,
) -> ChunkedDocument:
    """Chunk every section of a segmented document with one configuration.

    ``ranges`` and ``identifier`` are for experiments only (AFT-015 semantic
    chunking pilot): ``ranges(section, markdown)`` replaces the strategy's
    ranges within each section, and ``identifier`` replaces the configuration
    id in chunk ids. Both default to the configured strategy, so production
    chunking is unchanged. With custom ranges:

    - the ranges must be non-empty and tile each section exactly (no text is
      omitted or repeated), or ``ValueError`` is raised;
    - ``identifier`` is required, must be 32 lowercase hex characters and must
      differ from the configuration's id, so experimental chunk ids never
      collide with production ones;
    - the result still records ``config`` as its configuration, so it cannot
      pass ``verify_chunked_against_source`` or be reloaded from disk (both
      re-chunk with the stored configuration and require identical output):
      experimental output never masquerades as a production checkpoint.

    Raises:
        ChunkingLimitError: A resource limit was exceeded (nothing is returned).
        ValueError: Invalid experimental ranges or identifier.
    """
    if ranges is not None:
        if (
            identifier is None
            or not re.fullmatch(r"[0-9a-f]{32}", identifier)
            or identifier == config_id(config.to_dict())
        ):
            raise ValueError(
                "custom ranges need a 32-hex identifier that differs from the "
                "configuration id"
            )
    elif identifier is not None:
        raise ValueError("an identifier override is only allowed with custom ranges")
    pages = tuple(
        ChunkedPage(page.page_number, page.printed_page, page.chapter, page.region)
        for page in segmented.pages
    )
    inputs = [
        _SectionInput(
            ChunkedSection(
                section_id=section.section_id,
                ordinal=section.ordinal,
                parent_section_id=section.parent_section_id,
                depth=section.depth,
                kind=section.kind,
                heading_path=section.heading_path,
                region=section.region,
                region_kind=section.region_kind,
                chapter=section.chapter,
                chars=len(section.markdown),
                markdown_sha256=section.markdown_sha256,
                source_spans=section.source_spans,
                source_pages=section.source_pages,
                heading_only=section.heading_only,
                replacement_characters=section.replacement_characters,
                chunk_count=0,
            ),
            section.markdown,
        )
        for section in segmented.sections
    ]
    return _chunk(
        segmented.document,
        pages,
        inputs,
        source,
        config,
        ranges=ranges,
        identifier=identifier,
    )


def _chunk(
    document: DocumentMetadata,
    pages: tuple[ChunkedPage, ...],
    inputs: Sequence[_SectionInput],
    source: ChunkingSource,
    config: ChunkingConfig,
    *,
    ranges: Callable[[ChunkedSection, str], Iterable[tuple[int, int]]] | None = None,
    identifier: str | None = None,
) -> ChunkedDocument:
    all_ranges = _all_ranges(inputs, config, ranges)
    identifier = identifier or config_id(config.to_dict())
    sections: list[ChunkedSection] = []
    chunks: list[Chunk] = []
    warnings: list[ChunkingWarning] = []
    counts = dict.fromkeys(CHUNKING_WARNING_CODES, 0)
    span_total = 0
    for item, section_ranges in zip(inputs, all_ranges, strict=True):
        section = dataclasses.replace(item.section, chunk_count=len(section_ranges))
        sections.append(section)
        offsets = [span.offset for span in section.source_spans]
        ids: list[str] = []
        previous_end = 0
        for index, (start, end) in enumerate(section_ranges):
            spans = chunk_source_spans(section.source_spans, offsets, start, end)
            span_total += len(spans)
            if span_total > MAX_CHUNK_SOURCE_SPANS:
                raise ChunkingLimitError(
                    f"more than {MAX_CHUNK_SOURCE_SPANS:,} chunk page spans"
                )
            text = item.text[start:end]
            ids.append(chunk_id(identifier, section.section_id, start, end))
            chunks.append(
                Chunk(
                    chunk_id=ids[-1],
                    ordinal=len(chunks),
                    section_id=section.section_id,
                    index=index,
                    start=start,
                    end=end,
                    overlap_before=previous_end - start if index else 0,
                    text=text,
                    text_sha256=text_sha256(text),
                    pages=tuple(ordered_pages(spans)),
                    source_spans=tuple(ChunkSpan(*span) for span in spans),
                    whitespace_only=not text.strip(),
                    replacement_characters=text.count(_REPLACEMENT),
                )
            )
            previous_end = end
        for position, code in _split_codes(item.text, section_ranges):
            counts[code] += 1
            if len(warnings) < MAX_CHUNKING_WARNINGS:
                warnings.append(
                    ChunkingWarning(code, ids[position], section_ranges[position][1],
                                    _MESSAGES[code])
                )  # fmt: skip
    stats = chunking_stats(sections, chunks, counts, config)
    return ChunkedDocument(
        source=source,
        config=config,
        document=document,
        pages=pages,
        sections=tuple(sections),
        chunks=tuple(chunks),
        warnings=tuple(warnings),
        stats=_freeze(stats),
    )


def _all_ranges(
    inputs: Sequence[_SectionInput],
    config: ChunkingConfig,
    ranges: Callable[[ChunkedSection, str], Iterable[tuple[int, int]]] | None = None,
) -> list[tuple[tuple[int, int], ...]]:
    """Phase 1: every range, with limits enforced before any text is copied."""
    result: list[tuple[tuple[int, int], ...]] = []
    count = 0
    generated = 0
    for item in inputs:
        if not item.text.strip():
            result.append(())
            continue
        section_ranges: list[tuple[int, int]] = []
        produced = (
            chunk_ranges(item.text, config)
            if ranges is None
            else ranges(item.section, item.text)
        )
        for start, end in produced:
            count += 1
            generated += end - start
            if count > MAX_CHUNKS:
                raise ChunkingLimitError(f"more than {MAX_CHUNKS:,} chunks")
            if generated > MAX_GENERATED_CHARS:
                raise ChunkingLimitError(
                    f"more than {MAX_GENERATED_CHARS:,} generated characters"
                )
            section_ranges.append((start, end))
        if ranges is not None and not _tiles(section_ranges, len(item.text)):
            raise ValueError(
                f"section {item.section.section_id}: experimental ranges must be "
                "non-empty and tile the section exactly"
            )
        result.append(tuple(section_ranges))
    return result


def _tiles(ranges: Sequence[tuple[int, int]], length: int) -> bool:
    """Non-empty ranges covering ``[0, length)`` exactly, in order."""
    position = 0
    for start, end in ranges:
        if start != position or end <= start:
            return False
        position = end
    return position == length


def _split_codes(text: str, ranges: Sequence[tuple[int, int]]) -> list[tuple[int, str]]:
    """``(chunk position, code)`` for each reported split, in order.

    Only boundaries inside the section (``end < len(text)``) are checked.
    Ends increase strictly, so the backward searches never rescan text:
    linear in the section length.
    """
    result: list[tuple[int, str]] = []
    last_newline = -1  # last "\n" before the boundary's previous character
    last_break = -2  # last "\n\n" ending at or before the boundary
    newline_from = 0
    break_from = 0
    for position, (_, end) in enumerate(ranges):
        if end >= len(text):
            continue
        found = text.rfind("\n", newline_from, end - 1)
        if found >= 0:
            last_newline = found
        newline_from = max(newline_from, end - 1)
        found = text.rfind("\n\n", break_from, end)
        if found >= 0:
            last_break = found
        break_from = max(break_from, end - 1)

        before, after = text[end - 1], text[end]
        line_start = last_newline + 1  # line holding the character before
        inside_line = before != "\n"
        next_line_start = line_start if inside_line else end
        codes: list[str] = []
        if _is_joining(after) or before in _JOINERS:
            codes.append("combining-mark-split")
        elif not before.isspace() and not after.isspace():
            codes.append("mid-word-split")
        elif inside_line:
            codes.append("mid-line-split")
        if _line_matches(text, line_start, is_table_row) and _line_matches(
            text, next_line_start, is_table_row
        ):
            codes.append("table-split")
        if _line_matches(text, next_line_start, is_list_item) and (
            inside_line or _line_matches(text, line_start, is_list_item)
        ):
            codes.append("list-split")
        if text[max(end - 2, 0) : end] != "\n\n" and _starts_with_safety_word(
            text, last_break + 2
        ):
            codes.append("safety-text-split")
        result += [(position, code) for code in codes]
    return result


def _is_joining(char: str) -> bool:
    return char in _JOINERS or unicodedata.category(char).startswith("M")


def _line_matches(text: str, start: int, predicate: Any) -> bool:
    line = text[start : start + _LINE_PREFIX_CHARS]
    return bool(predicate(line.split("\n", 1)[0]))


def _starts_with_safety_word(text: str, start: int) -> bool:
    head = text[start : start + 64].lstrip("#*_> \t")
    return any(
        head.startswith(word) and not head[len(word) : len(word) + 1].isalpha()
        for word in _SAFETY_WORDS
    )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def chunking_stats(
    sections: Sequence[ChunkedSection],
    chunks: Sequence[Chunk],
    warnings_by_code: Mapping[str, int],
    config: ChunkingConfig,
) -> dict[str, Any]:
    """Wire-form statistics. All sizes are Unicode code points.

    ``amplification`` and ``chunk_chars`` are ``None`` when nothing was
    chunked (no division by zero).
    """
    skipped = [section for section in sections if section.chunk_count == 0]
    section_chars = sum(section.chars for section in sections)
    separator_chars = sum(
        (len(section.source_spans) - 1) * len(PAGE_SEPARATOR) for section in sections
    )
    skipped_chars = sum(section.chars for section in skipped)
    chunked_chars = section_chars - skipped_chars
    lengths = [chunk.end - chunk.start for chunk in chunks]
    generated = sum(lengths)
    generated_source = sum(
        span.end - span.start for chunk in chunks for span in chunk.source_spans
    )
    heading_only = {s.section_id for s in sections if s.heading_only}
    return {
        "input_sections": len(sections),
        "chunked_sections": len(sections) - len(skipped),
        "skipped_sections": len(skipped),
        "skipped_section_ids": [s.section_id for s in skipped][
            :MAX_SKIPPED_SECTION_IDS
        ],
        "section_chars": section_chars,
        "separator_chars": separator_chars,
        "source_chars": section_chars - separator_chars,
        "skipped_chars": skipped_chars,
        "chunked_chars": chunked_chars,
        "chunks": len(chunks),
        "generated_chars": generated,
        "generated_source_chars": generated_source,
        "generated_separator_chars": generated - generated_source,
        "overlap_chars": generated - chunked_chars,
        "amplification": round(generated / chunked_chars, 4) if chunked_chars else None,
        "chunk_chars": (
            {
                "min": min(lengths),
                "max": max(lengths),
                "mean": round(generated / len(lengths), 2),
                "median": float(statistics.median(lengths)),
            }
            if lengths
            else None
        ),
        "oversized_sections": sum(
            1 for s in sections if s.chunk_count and s.chars > config.chunk_size
        ),
        "max_chunks_per_section": max((s.chunk_count for s in sections), default=0),
        "heading_only_chunks": sum(1 for c in chunks if c.section_id in heading_only),
        "whitespace_only_chunks": sum(1 for c in chunks if c.whitespace_only),
        "separator_only_chunks": sum(1 for c in chunks if not c.source_spans),
        "multi_page_chunks": sum(1 for c in chunks if len(c.pages) > 1),
        "replacement_characters": sum(c.replacement_characters for c in chunks),
        "warnings_by_code": dict(warnings_by_code),
    }


# ---------------------------------------------------------------------------
# Self-check (load)
# ---------------------------------------------------------------------------


def _checked(
    data: Mapping[str, Any], error: type[SchemaValidationError]
) -> ChunkedDocument:
    model = validate_chunked_checkpoint(data, error=error)
    chunks_by_section: dict[str, list[Any]] = {}
    for chunk in model.chunks:
        chunks_by_section.setdefault(chunk.section_id, []).append(chunk)
    inputs = []
    for section in model.sections:
        pieces = [c.text[c.overlap_before :] for c in chunks_by_section.get(
            section.section_id, [])]  # fmt: skip
        # A skipped section's whitespace is not stored. Its text is never
        # rebuilt (``chars`` is untrusted and unbounded here): an empty text
        # is skipped the same way, and statistics use ``section.chars``.
        text = "".join(pieces)
        inputs.append(
            _SectionInput(
                ChunkedSection(
                    section_id=section.section_id,
                    ordinal=section.ordinal,
                    parent_section_id=section.parent_section_id,
                    depth=section.depth,
                    kind=section.kind,
                    heading_path=tuple(section.heading_path),
                    region=section.region,
                    region_kind=section.region_kind,
                    chapter=chapter_from_model(section.chapter),
                    chars=section.chars,
                    markdown_sha256=section.markdown_sha256,
                    source_spans=tuple(
                        SourceSpan(s.page_number, s.start, s.end, s.offset)
                        for s in section.source_spans
                    ),
                    source_pages=tuple(section.source_pages),
                    heading_only=section.heading_only,
                    replacement_characters=section.replacement_characters,
                    chunk_count=0,
                ),
                text,
            )
        )
    pages = tuple(
        ChunkedPage(
            page.page_number,
            printed_page_from_model(page.printed_page),
            chapter_from_model(page.chapter),
            page.region,
        )
        for page in model.pages
    )
    stored = model.chunker.config
    config = ChunkingConfig(
        strategy=stored.strategy,
        chunk_size=stored.chunk_size,
        overlap=stored.overlap,
        separators=tuple(stored.separators),
        unit=stored.unit,
    )
    source = ChunkingSource(
        model.source.filename, model.source.sha256, model.source.schema_version
    )
    try:
        document = _chunk(
            document_from_model(model.document), pages, inputs, source, config
        )
    except ChunkingLimitError as exc:
        raise error([("", str(exc))]) from exc
    rebuilt = document.to_dict()
    if rebuilt != dict(data):
        raise error(
            [
                (
                    _first_difference(rebuilt, data),
                    "differs from re-chunking the file's own sections "
                    "(boundaries, statistics or warnings are inconsistent)",
                )
            ]
        )
    return document


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def chunk_segmented_file(path: str | Path, config: ChunkingConfig) -> ChunkedDocument:
    """Load a segmented checkpoint (2.3) and chunk it.

    The file is read once (bounded); the same bytes are hashed
    (``source.sha256``) and parsed.

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: Too large, not JSON, or not valid 2.3.
        ChunkingLimitError: A resource limit was exceeded.
    """
    started = time.perf_counter()
    path = Path(path)
    raw = read_bounded_bytes(path)
    segmented = SegmentedDocument.from_dict(parse_checkpoint_json(raw, str(path)))
    chunked = chunk_document(
        segmented,
        ChunkingSource(filename=path.name, sha256=hashlib.sha256(raw).hexdigest()),
        config,
    )
    _log_summary(chunked, time.perf_counter() - started)
    return chunked


def _log_summary(chunked: ChunkedDocument, seconds: float) -> None:
    """Statistics only: document content is never logged."""
    stats = chunked.stats
    name = bounded_text(chunked.source.filename, 120)
    logger.info(
        "Chunked %s (%s, %d %s, overlap %d): %d sections -> %d chunks, %d skipped, "
        "%d generated chars from %d (amplification %s) (%.2f s)",
        name,
        chunked.config.strategy,
        chunked.config.chunk_size,
        chunked.config.unit,
        chunked.config.overlap,
        stats["input_sections"],
        stats["chunks"],
        stats["skipped_sections"],
        stats["generated_chars"],
        stats["chunked_chars"],
        stats["amplification"],
        seconds,
    )
    counts = {code: count for code, count in stats["warnings_by_code"].items() if count}
    if counts:
        logger.warning("%s: chunk boundary splits %s", name, counts)


def save_chunked_json(
    document: ChunkedDocument,
    output_path: str | Path,
    *,
    protected: Sequence[str | Path | None] = (),
    overwrite: bool = False,
) -> Path:
    """Validate, then write a chunked checkpoint atomically.

    ``check_output_path`` (schema 2.4) runs first, so the input, protected
    paths, PDFs, symlinks and any file that is not already a chunked
    checkpoint are never replaced. The data is checked exactly as
    ``load_chunked_json`` checks it, and its serialized size against
    ``MAX_CHUNKED_OUTPUT_BYTES``, before anything is written.

    Raises:
        ProtectedPathError: The output path is refused.
        SchemaValidationError: The document is invalid (a bug).
        ChunkingLimitError: The serialized file would be too large.
        OSError: The output cannot be written.
    """
    check_output_path(
        output_path,
        protected=protected,
        overwrite=overwrite,
        schema_version=CHUNKED_SCHEMA_VERSION,
    )
    data = document.to_dict()
    _checked(data, SchemaValidationError)
    # Same serialization as write_json_atomic, which serializes again (the
    # extra pass is bounded by the limits above and keeps that helper unchanged).
    size = len(json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))
    if size > MAX_CHUNKED_OUTPUT_BYTES:
        raise ChunkingLimitError(
            f"output would be {size:,} bytes, over the "
            f"{MAX_CHUNKED_OUTPUT_BYTES:,}-byte limit"
        )
    path = write_json_atomic(data, output_path)
    logger.info("Wrote chunked JSON: %s", path)
    return path


def load_chunked_json(path: str | Path) -> ChunkedDocument:
    """Load and check a chunked checkpoint (schema 2.4).

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: Too large, not JSON, or not valid 2.4.
    """
    return ChunkedDocument.from_dict(
        parse_checkpoint_json(read_bounded_bytes(path), str(path))
    )


# ---------------------------------------------------------------------------
# Verification against the source
# ---------------------------------------------------------------------------


def verify_chunked_against_source(
    chunked: ChunkedDocument, segmented_path: str | Path
) -> None:
    """Check a chunked document against the segmented file it claims to come from.

    The only check that proves content correctness: the file's SHA-256 must
    match ``source.sha256``, and chunking that (validated) file again with the
    stored configuration must give an identical document: the same section
    metadata and text (including skipped sections), page index, document
    metadata, chunks, offsets, page spans, warnings and statistics.

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: The file is not a valid 2.3 checkpoint.
        SourceMismatchError: The chunked document does not match the file.
    """
    path = Path(segmented_path)
    raw = read_bounded_bytes(path)
    sha256 = hashlib.sha256(raw).hexdigest()
    if sha256 != chunked.source.sha256:
        raise SourceMismatchError(
            f"{path.name}: SHA-256 {sha256[:12]}... does not match the recorded "
            f"source {chunked.source.sha256[:12]}..."
        )
    segmented = SegmentedDocument.from_dict(parse_checkpoint_json(raw, str(path)))
    expected = chunk_document(segmented, chunked.source, chunked.config)
    if expected != chunked:
        where = _first_difference(expected.to_dict(), chunked.to_dict())
        raise SourceMismatchError(
            bounded_text(f"{path.name}: differs from chunking the source at {where}",
                         2000)
        )  # fmt: skip
