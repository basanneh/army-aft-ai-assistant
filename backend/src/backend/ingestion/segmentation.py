"""Deterministic, hierarchical section segmentation of cleaned Markdown (AFT-007).

Input: a cleaned checkpoint (schema 2.2, AFT-006). Output: a separate
segmented checkpoint (schema 2.3). Nothing upstream is modified.

How it works (see the README, "Section Segmentation", for the full rules):

1. **Regions** come only from authoritative page metadata (``schema.page_regions``):
   ``front-matter``, ``chapter-<n>``, a back-matter region per named printed
   label (``glossary``...), or ``unassigned-p<page>`` for content pages with
   no evidence. Sections never cross a region boundary.
2. **Protected lines** (code blocks and HTML blocks of CommonMark types 1-6,
   ``markdown_normalization.protected_line_numbers(..., extended_html=True)``)
   are computed once over all pages joined, so a block opened on one page
   still protects the next. No heading inside one is a boundary.
3. **Boundaries**: every other ATX heading line (``markdown_headings``) that
   is not inside a blockquote, list or table starts a section. A section owns
   everything from the first character of its heading line up to the next
   boundary, across pages, within its region. Content at the start of a
   region before any heading is owned by one ``preamble`` section.
4. **Hierarchy and identifiers** come from ``schema.replay_hierarchy``: the
   parent is the nearest preceding lower-level heading in the same region.
   Heading levels are used exactly as extracted, never rewritten; level
   inversions are reported, not repaired.

Every character of every cleaned page belongs to exactly one span. A
section's ``markdown`` is its page slices joined by ``PAGE_SEPARATOR`` (the
only synthetic text); each span records where its slice starts. Offsets are
Unicode code points, page-local, end exclusive.

All document content is untrusted data: it is copied, never executed,
rendered, interpreted or fetched. Segmentation is **not** a prompt-injection
defense. Logs contain statistics only.
"""

import hashlib
import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from backend.ingestion.cleaning import (
    CleanedDocument,
    check_output_path,
    read_bounded_bytes,
)
from backend.ingestion.markdown_headings import (
    LINE_ENDING,
    AtxHeading,
    indent_width,
    is_blank,
    is_container_heading_like,
    is_list_item,
    is_setext_underline,
    iter_lines,
    parse_atx_heading,
    starts_container,
)
from backend.ingestion.markdown_normalization import protected_line_numbers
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
    CLEANED_SCHEMA_VERSION,
    MAX_SEGMENTATION_WARNINGS,
    PAGE_SEPARATOR,
    SEGMENTATION_RULES_VERSION,
    SEGMENTATION_WARNING_CODES,
    SEGMENTED_SCHEMA_VERSION,
    SEGMENTER_NAME,
    InvalidExtractionFileError,
    PageStatus,
    RegionEvidence,
    RegionKind,
    SchemaValidationError,
    SectionKind,
    bounded_text,
    is_heading_only,
    page_regions,
    replay_hierarchy,
    segmentation_stats,
    text_sha256,
    validate_segmented_checkpoint,
)

logger = logging.getLogger(__name__)

MAX_REPORTED_PROBLEMS = 20
_REPLACEMENT = "\ufffd"
_TITLE_CHARS_IN_MESSAGES = 80
_CODE_ORDER = {code: index for index, code in enumerate(SEGMENTATION_WARNING_CODES)}

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Heading:
    level: int
    text: str
    """Inline Markdown of the heading, exactly as written."""
    title: str
    """``text`` without one outer emphasis pair (derived)."""


@dataclass(frozen=True, slots=True)
class SourceSpan:
    page_number: int
    start: int
    """Inclusive offset in the cleaned page Markdown (Unicode code points)."""
    end: int
    """Exclusive offset in the cleaned page Markdown."""
    offset: int
    """Where this slice starts in the section's ``markdown``."""


@dataclass(frozen=True, slots=True)
class Section:
    section_id: str
    ordinal: int
    """Position in document order (0-based)."""
    parent_section_id: str | None
    depth: int
    kind: SectionKind
    heading: Heading | None
    """``None`` for a preamble (content before a region's first heading)."""
    heading_path: tuple[str, ...]
    region: str
    region_kind: RegionKind
    chapter: Chapter | None
    """Chapter metadata of the section's first page (AFT-004), never parsed
    from heading text."""
    markdown: str
    markdown_sha256: str
    source_spans: tuple[SourceSpan, ...]
    start_page: int
    end_page: int
    source_pages: tuple[int, ...]
    heading_only: bool
    replacement_characters: int


@dataclass(frozen=True, slots=True)
class SegmentedPage:
    page_number: int
    printed_page: PrintedPage | None
    chapter: Chapter | None
    status: PageStatus
    region: str | None
    """``None`` for a page without content."""
    chars: int


@dataclass(frozen=True, slots=True)
class SegmentationWarning:
    code: str
    page_number: int | None
    section_id: str | None
    message: str


@dataclass(frozen=True, slots=True)
class SegmentationSource:
    """The cleaned checkpoint that was segmented."""

    filename: str
    sha256: str
    """SHA-256 of the exact bytes that were parsed and segmented."""
    schema_version: str = CLEANED_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class SegmentedDocument:
    source: SegmentationSource
    document: DocumentMetadata
    """Document identity and provenance, copied unchanged from the source."""
    pages: tuple[SegmentedPage, ...]
    sections: tuple[Section, ...]
    warnings: tuple[SegmentationWarning, ...]
    """At most ``MAX_SEGMENTATION_WARNINGS``, in detection order."""
    stats: Mapping[str, Any]
    """Read-only wire-form statistics (``schema.segmentation_stats``)."""
    rules_version: str = SEGMENTATION_RULES_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Schema 2.3 wire form."""
        return {
            "schema_version": SEGMENTED_SCHEMA_VERSION,
            "source": {
                "filename": self.source.filename,
                "sha256": self.source.sha256,
                "schema_version": self.source.schema_version,
            },
            "segmenter": {
                "name": SEGMENTER_NAME,
                "rules_version": self.rules_version,
                "page_separator": PAGE_SEPARATOR,
            },
            "total_pages": len(self.pages),
            "document": document_to_dict(self.document),
            "pages": [
                {
                    "page_number": page.page_number,
                    "printed_page": printed_page_to_dict(page.printed_page),
                    "chapter": chapter_to_dict(page.chapter),
                    "status": page.status,
                    "region": page.region,
                    "chars": page.chars,
                }
                for page in self.pages
            ],
            "sections": [_section_to_dict(section) for section in self.sections],
            "warnings": [
                {
                    "code": warning.code,
                    "page_number": warning.page_number,
                    "section_id": warning.section_id,
                    "message": warning.message,
                }
                for warning in self.warnings
            ],
            "stats": _thaw(self.stats),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SegmentedDocument":
        """Rebuild a segmented document from its wire form (schema 2.3).

        Two checks, both without any outside reference:

        1. ``schema.validate_segmented_checkpoint`` (structure and
           self-consistency, including page tiling and the parent rule);
        2. the file's own pages are reconstructed from its spans and
           segmented again; the result must equal the file exactly, so
           statistics, warnings and boundaries are consistent with the text.

        Neither proves the text matches the real source: see
        ``verify_segmented_against_source``.

        Raises:
            InvalidExtractionFileError: The data is not a valid 2.3 checkpoint.
        """
        return _checked(data, InvalidExtractionFileError)


def _section_to_dict(section: Section) -> dict[str, Any]:
    heading = section.heading
    return {
        "section_id": section.section_id,
        "ordinal": section.ordinal,
        "parent_section_id": section.parent_section_id,
        "depth": section.depth,
        "kind": section.kind,
        "heading": (
            {"level": heading.level, "text": heading.text, "title": heading.title}
            if heading is not None
            else None
        ),
        "heading_path": list(section.heading_path),
        "region": section.region,
        "region_kind": section.region_kind,
        "chapter": chapter_to_dict(section.chapter),
        "markdown": section.markdown,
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
        "start_page": section.start_page,
        "end_page": section.end_page,
        "source_pages": list(section.source_pages),
        "heading_only": section.heading_only,
        "replacement_characters": section.replacement_characters,
    }


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _PageInput:
    page_number: int
    printed_page: PrintedPage | None
    chapter: Chapter | None
    status: PageStatus
    markdown: str


@dataclass(slots=True)
class _Flat:
    """A section under construction (before hierarchy and identifiers)."""

    heading: AtxHeading | None
    region: str
    region_kind: RegionKind
    chapter: Chapter | None
    start_page: int
    spans: list[SourceSpan] = field(default_factory=list)
    parts: list[str] = field(default_factory=list)
    length: int = 0

    def add(self, page_number: int, text: str, start: int, end: int) -> None:
        if self.parts:
            self.parts.append(PAGE_SEPARATOR)
            self.length += len(PAGE_SEPARATOR)
        self.spans.append(SourceSpan(page_number, start, end, self.length))
        self.parts.append(text[start:end])
        self.length += end - start


class _WarningLog:
    """Counts every warning; keeps the first ``MAX_SEGMENTATION_WARNINGS``."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.items: list[tuple[str, int | None, int | None, str]] = []

    def add(
        self, code: str, page: int | None, section_index: int | None, message: str
    ) -> None:
        self.counts[code] = self.counts.get(code, 0) + 1
        if len(self.items) < MAX_SEGMENTATION_WARNINGS:
            self.items.append((code, page, section_index, message))


def segment_document(
    cleaned: CleanedDocument, source: SegmentationSource
) -> SegmentedDocument:
    """Segment a cleaned document (pure: no I/O)."""
    pages = [
        _PageInput(
            page_number=page.page_number,
            printed_page=page.printed_page,
            chapter=page.chapter,
            status=page.status,
            markdown=page.markdown,
        )
        for page in cleaned.pages
    ]
    return _segment(cleaned.document, pages, source)


def _segment(
    document: DocumentMetadata,
    pages: Sequence[_PageInput],
    source: SegmentationSource,
) -> SegmentedDocument:
    log = _WarningLog()
    regions = page_regions(
        [
            RegionEvidence(
                page_number=page.page_number,
                has_content=bool(page.markdown),
                chapter_number=page.chapter.number if page.chapter else None,
                label_kind=page.printed_page.kind if page.printed_page else None,
                label_prefix=page.printed_page.prefix if page.printed_page else None,
            )
            for page in pages
        ]
    )
    _region_warnings(pages, regions, log)
    protected = _protected_lines(pages, log)
    flat = _split(pages, regions, protected, log)

    hierarchy = replay_hierarchy(flat)
    sections = tuple(
        _finish(index, item, node)
        for index, (item, node) in enumerate(zip(flat, hierarchy.nodes, strict=True))
    )
    _section_warnings(sections, hierarchy, log)

    segmented_pages = tuple(
        SegmentedPage(
            page_number=page.page_number,
            printed_page=page.printed_page,
            chapter=page.chapter,
            status=page.status,
            region=region[0] if region else None,
            chars=len(page.markdown),
        )
        for page, region in zip(pages, regions, strict=True)
    )
    warnings = _resolve_warnings(log, sections)
    stats = segmentation_stats(segmented_pages, sections, hierarchy, log.counts)
    return SegmentedDocument(
        source=source,
        document=document,
        pages=segmented_pages,
        sections=sections,
        warnings=warnings,
        stats=_freeze(stats),
    )


def _region_warnings(
    pages: Sequence[_PageInput],
    regions: Sequence[tuple[str, RegionKind] | None],
    log: _WarningLog,
) -> None:
    previous: str | None = None
    for page, region in zip(pages, regions, strict=True):
        if region is None:
            continue
        if region[1] == "unassigned" and region[0] != previous:
            log.add(
                "missing-region-metadata",
                page.page_number,
                None,
                f"page {page.page_number} has content but no chapter or printed-"
                f"label evidence; it starts its own region {region[0]!r} and is "
                "not merged into a neighboring region",
            )
        previous = region[0]


def _line_count(text: str) -> int:
    return sum(1 for _ in LINE_ENDING.finditer(text)) + 1


def _protected_lines(
    pages: Sequence[_PageInput], log: _WarningLog
) -> dict[int, set[int]]:
    """Page index -> protected line numbers, with protection across pages.

    The content pages are joined with ``PAGE_SEPARATOR`` (one blank line
    between pages) and a sentinel heading line is appended: if the sentinel
    is protected, some block is never closed. One pass, one joined copy.
    """
    content = [index for index, page in enumerate(pages) if page.markdown]
    first_lines: list[int] = []
    counts: list[int] = []
    line = 0
    for index in content:
        first_lines.append(line)
        counts.append(_line_count(pages[index].markdown))
        line += counts[-1] + 1  # the separator adds one blank line
    sentinel = line
    joined = PAGE_SEPARATOR.join(pages[index].markdown for index in content)
    protected = protected_line_numbers(
        joined + PAGE_SEPARATOR + "#", extended_html=True
    )

    result: dict[int, set[int]] = {}
    crossings: set[int] = set()
    cursor = 0
    for number in protected:
        if number >= sentinel:
            break
        while cursor + 1 < len(content) and number >= first_lines[cursor + 1]:
            cursor += 1
        local = number - first_lines[cursor]
        if local >= counts[cursor]:  # the blank separator line after this page
            if cursor + 1 < len(content) and cursor not in crossings:
                crossings.add(cursor)
                next_page = pages[content[cursor + 1]].page_number
                log.add(
                    "protected-block-crosses-page",
                    next_page,
                    None,
                    f"a code or HTML block continues from page "
                    f"{pages[content[cursor]].page_number} onto page {next_page}; "
                    "headings inside it are not section boundaries",
                )
            continue
        result.setdefault(content[cursor], set()).add(local)

    if protected and protected[-1] == sentinel:
        position = len(protected) - 1
        while position > 0 and protected[position - 1] == protected[position] - 1:
            position -= 1
        start = protected[position]
        owner = max(
            (i for i, first in enumerate(first_lines) if first <= start), default=0
        )
        page_number = pages[content[owner]].page_number if content else None
        log.add(
            "unclosed-protected-block",
            page_number,
            None,
            "a code or HTML block is never closed: everything from page "
            f"{page_number} to the end of the document is protected, so no "
            "heading there is a section boundary",
        )
    return result


def _split(
    pages: Sequence[_PageInput],
    regions: Sequence[tuple[str, RegionKind] | None],
    protected: Mapping[int, set[int]],
    log: _WarningLog,
) -> list[_Flat]:
    """Cut the pages into flat sections at heading boundaries (one pass)."""
    flat: list[_Flat] = []
    current: _Flat | None = None
    region_key: str | None = None
    in_list = False
    no_lines: set[int] = set()
    for index, page in enumerate(pages):
        region = regions[index]
        if region is None:
            continue
        if region[0] != region_key:  # never connect regions
            region_key = region[0]
            current = None
            in_list = False
        text = page.markdown
        page_protected = protected.get(index, no_lines)
        open_start = 0 if current is not None else -1
        after_blank = True  # a page starts after the separator's blank line
        paragraph_before = False  # previous line could carry a Setext underline
        for number, (start, end, _) in enumerate(iter_lines(text)):
            line = text[start:end]
            boundary: AtxHeading | None = None
            note: tuple[str, str] | None = None
            if number in page_protected:
                after_blank = paragraph_before = False
            else:
                parsed = parse_atx_heading(line)
                blank = is_blank(line)
                if parsed is not None:
                    if parsed.indent and in_list:
                        note = (
                            "heading-in-container",
                            "indented heading inside a list item",
                        )
                    else:
                        boundary = parsed
                elif is_container_heading_like(line):
                    note = (
                        "heading-in-container",
                        "heading-like text inside a blockquote, list item or table",
                    )
                elif paragraph_before and is_setext_underline(line):
                    note = (
                        "possible-setext-heading",
                        "line looks like a Setext heading underline; Setext "
                        "headings are not supported and are not boundaries",
                    )
                # List state, as in markdown_normalization._mark_protected.
                if boundary is not None:
                    in_list = False
                elif is_list_item(line):
                    in_list = True
                elif not blank and after_blank and indent_width(line) < 2:
                    in_list = False
                paragraph_before = not (
                    blank
                    or parsed is not None
                    or starts_container(line)
                    or is_setext_underline(line)
                )
                after_blank = blank
            if boundary is not None:
                if current is not None and 0 <= open_start < start:
                    current.add(page.page_number, text, open_start, start)
                current = _Flat(
                    boundary, region[0], region[1], page.chapter, page.page_number
                )
                flat.append(current)
                open_start = start
            elif current is None:
                current = _Flat(
                    None, region[0], region[1], page.chapter, page.page_number
                )
                flat.append(current)
                open_start = start
                log.add(
                    "preamble-content",
                    page.page_number,
                    len(flat) - 1,
                    f"content before the first heading of region {region[0]!r} is "
                    "kept in a preamble section",
                )
            if note is not None:
                log.add(
                    note[0],
                    page.page_number,
                    len(flat) - 1,
                    f"line {number + 1}: {note[1]}",
                )
        if current is not None and 0 <= open_start < len(text):
            current.add(page.page_number, text, open_start, len(text))
    return flat


def _finish(index: int, item: _Flat, node: Any) -> Section:
    markdown = "".join(item.parts)
    heading = (
        Heading(item.heading.level, item.heading.text, item.heading.title)
        if item.heading is not None
        else None
    )
    spans = tuple(item.spans)
    return Section(
        section_id=node.section_id,
        ordinal=index,
        parent_section_id=node.parent_section_id,
        depth=node.depth,
        kind="heading" if heading is not None else "preamble",
        heading=heading,
        heading_path=node.heading_path,
        region=item.region,
        region_kind=item.region_kind,
        chapter=item.chapter,
        markdown=markdown,
        markdown_sha256=text_sha256(markdown),
        source_spans=spans,
        start_page=spans[0].page_number,
        end_page=spans[-1].page_number,
        source_pages=tuple(span.page_number for span in spans),
        heading_only=heading is not None and is_heading_only(markdown),
        replacement_characters=markdown.count(_REPLACEMENT),
    )


def _title(text: str) -> str:
    return bounded_text(text, _TITLE_CHARS_IN_MESSAGES)


def _section_warnings(
    sections: Sequence[Section], hierarchy: Any, log: _WarningLog
) -> None:
    first_by_title: dict[str, str] = {}
    for index, section in enumerate(sections):
        heading = section.heading
        if heading is not None:
            if not heading.title.strip():
                log.add(
                    "empty-heading",
                    section.start_page,
                    index,
                    f"level {heading.level} heading with no title",
                )
            elif heading.title in first_by_title:
                log.add(
                    "repeated-title",
                    section.start_page,
                    index,
                    f"title {_title(heading.title)!r} also used by "
                    f"{first_by_title[heading.title]!r}",
                )
            else:
                first_by_title[heading.title] = section.section_id
        if section.replacement_characters:
            log.add(
                "damaged-text",
                section.start_page,
                index,
                f"{section.replacement_characters} U+FFFD replacement characters "
                "(damaged text layer), kept unchanged",
            )
    for index, parent_level, level in hierarchy.skipped_levels:
        log.add(
            "skipped-level",
            sections[index].start_page,
            index,
            f"level {parent_level} -> {level}: no intermediate heading is invented",
        )
    position = {section.section_id: index for index, section in enumerate(sections)}
    for inversion in hierarchy.inversions:
        label = "; a 'Chapter N' label" if inversion["chapter_label"] else ""
        log.add(
            "level-inversion",
            inversion["page_number"],
            position[inversion["section_id"]],
            f"level {inversion['level']} heading (parent level "
            f"{inversion['parent_level']}) followed by a level "
            f"{inversion['next_level']} heading{label}; levels are kept as extracted",
        )


def _resolve_warnings(
    log: _WarningLog, sections: Sequence[Section]
) -> tuple[SegmentationWarning, ...]:
    items = sorted(
        log.items,
        key=lambda item: (
            item[1] or 0,
            item[2] if item[2] is not None else -1,
            _CODE_ORDER[item[0]],
            item[3],
        ),
    )
    return tuple(
        SegmentationWarning(
            code=code,
            page_number=page,
            section_id=sections[index].section_id if index is not None else None,
            message=bounded_text(message, 300),
        )
        for code, page, index, message in items
    )


# ---------------------------------------------------------------------------
# Reconstruction and self-consistency
# ---------------------------------------------------------------------------


def reconstruct_pages(sections: Sequence[Any]) -> dict[int, str]:
    """Rebuild page Markdown from section slices (assumes valid tiling).

    Uses only the spans and the section text, not the segmentation logic, so
    it is an independent check of ownership.
    """
    pieces: dict[int, list[str]] = {}
    for section in sections:
        for span in section.source_spans:
            pieces.setdefault(span.page_number, []).append(
                section.markdown[span.offset : span.offset + span.end - span.start]
            )
    return {number: "".join(parts) for number, parts in pieces.items()}


def _checked(
    data: Mapping[str, Any], error: type[SchemaValidationError]
) -> SegmentedDocument:
    model = validate_segmented_checkpoint(data, error=error)
    texts = reconstruct_pages(model.sections)
    pages = [
        _PageInput(
            page_number=page.page_number,
            printed_page=printed_page_from_model(page.printed_page),
            chapter=chapter_from_model(page.chapter),
            status=page.status,
            markdown=texts.get(page.page_number, ""),
        )
        for page in model.pages
    ]
    source = SegmentationSource(
        filename=model.source.filename,
        sha256=model.source.sha256,
        schema_version=model.source.schema_version,
    )
    document = _segment(document_from_model(model.document), pages, source)
    rebuilt = document.to_dict()
    if rebuilt != dict(data):
        raise error(
            [
                (
                    _first_difference(rebuilt, data),
                    "differs from a re-segmentation of the file's own pages "
                    "(statistics, warnings or boundaries are inconsistent)",
                )
            ]
        )
    return document


def _first_difference(expected: Any, actual: Any, location: str = "") -> str:
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        for key in sorted(expected.keys() | actual.keys(), key=str):
            if expected.get(key) != actual.get(key):
                where = f"{location}.{key}" if location else str(key)
                return _first_difference(expected.get(key), actual.get(key), where)
    if isinstance(expected, list) and isinstance(actual, list):
        for index, (left, right) in enumerate(zip(expected, actual, strict=False)):
            if left != right:
                return _first_difference(left, right, f"{location}[{index}]")
        if len(expected) != len(actual):
            return f"{location} (length {len(actual)}, expected {len(expected)})"
    return location or "(root)"


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def segment_cleaned_file(path: str | Path) -> SegmentedDocument:
    """Load a cleaned checkpoint (2.2) and segment it.

    The file is read once (bounded); the same bytes are hashed
    (``source.sha256``) and parsed.

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: Too large, not JSON, or not valid 2.2.
    """
    started = time.perf_counter()
    path = Path(path)
    raw = read_bounded_bytes(path)
    cleaned = CleanedDocument.from_dict(parse_checkpoint_json(raw, str(path)))
    segmented = segment_document(
        cleaned,
        SegmentationSource(filename=path.name, sha256=hashlib.sha256(raw).hexdigest()),
    )
    _log_summary(segmented, time.perf_counter() - started)
    return segmented


def _log_summary(segmented: SegmentedDocument, seconds: float) -> None:
    """Statistics only: document content is never logged."""
    stats = segmented.stats
    name = bounded_text(segmented.source.filename, 120)
    logger.info(
        "Segmented %s: %d sections (%d headed, %d preamble), %d multi-page, "
        "max depth %d, %d regions, %d level inversions, %d skipped levels (%.2f s)",
        name,
        stats["sections"],
        stats["heading_sections"],
        stats["preamble_sections"],
        stats["multi_page_sections"],
        stats["max_depth"],
        len(stats["regions"]),
        len(stats["level_inversions"]),
        stats["skipped_levels"],
        seconds,
    )
    counts = {code: count for code, count in stats["warnings_by_code"].items() if count}
    if counts:
        logger.warning("%s: segmentation warnings %s", name, counts)


def save_segmented_json(
    document: SegmentedDocument,
    output_path: str | Path,
    *,
    protected: Sequence[str | Path | None] = (),
    overwrite: bool = False,
) -> Path:
    """Validate, then write a segmented checkpoint atomically.

    ``check_output_path`` (schema 2.3) runs first, so the input, protected
    paths, PDFs, symlinks and any file that is not already a segmented
    checkpoint are never replaced. The data is checked exactly as
    ``load_segmented_json`` checks it before anything is written.

    Raises:
        ProtectedPathError: The output path is refused.
        SchemaValidationError: The document is invalid (a bug).
        OSError: The output cannot be written.
    """
    check_output_path(
        output_path,
        protected=protected,
        overwrite=overwrite,
        schema_version=SEGMENTED_SCHEMA_VERSION,
    )
    data = document.to_dict()
    _checked(data, SchemaValidationError)
    path = write_json_atomic(data, output_path)
    logger.info("Wrote segmented JSON: %s", path)
    return path


def load_segmented_json(path: str | Path) -> SegmentedDocument:
    """Load and check a segmented checkpoint (schema 2.3).

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: Too large, not JSON, or not valid 2.3.
    """
    return SegmentedDocument.from_dict(
        parse_checkpoint_json(read_bounded_bytes(path), str(path))
    )


# ---------------------------------------------------------------------------
# Verification against the source
# ---------------------------------------------------------------------------


def verify_segmented_against_source(
    segmented: SegmentedDocument, cleaned_path: str | Path
) -> None:
    """Check a segmented document against the cleaned file it claims to come from.

    The only check that proves content correctness (validation proves
    consistency only): the file's SHA-256 must match ``source.sha256``; every
    cleaned page, rebuilt from the section slices, must equal the source page
    exactly; page metadata and document metadata must be identical; and
    segmenting the source again must give an identical result.

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: The file is not a valid 2.2 checkpoint.
        SourceMismatchError: The segmented document does not match the file.
    """
    path = Path(cleaned_path)
    raw = read_bounded_bytes(path)
    sha256 = hashlib.sha256(raw).hexdigest()
    if sha256 != segmented.source.sha256:
        raise SourceMismatchError(
            f"{path.name}: SHA-256 {sha256[:12]}... does not match the recorded "
            f"source {segmented.source.sha256[:12]}..."
        )
    cleaned = CleanedDocument.from_dict(parse_checkpoint_json(raw, str(path)))
    problems = list(_source_problems(segmented, cleaned))
    if not problems and segment_document(cleaned, segmented.source) != segmented:
        problems.append("segmenting the source again gives a different result")
    if problems:
        shown = "; ".join(problems[:MAX_REPORTED_PROBLEMS])
        more = len(problems) - MAX_REPORTED_PROBLEMS
        suffix = f"; ... and {more} more" if more > 0 else ""
        raise SourceMismatchError(bounded_text(f"{path.name}: {shown}{suffix}", 2000))


def _source_problems(
    segmented: SegmentedDocument, cleaned: CleanedDocument
) -> Iterator[str]:
    if segmented.document != cleaned.document:
        yield "document metadata differs from the source"
    if len(segmented.pages) != len(cleaned.pages):
        yield (f"{len(segmented.pages)} pages but the source has {len(cleaned.pages)}")
        return
    texts = reconstruct_pages(segmented.sections)
    for page, source in zip(segmented.pages, cleaned.pages, strict=True):
        where = f"page {source.page_number}"
        if (page.page_number, page.printed_page, page.chapter, page.status) != (
            source.page_number,
            source.printed_page,
            source.chapter,
            source.status,
        ):
            yield f"{where}: page metadata differs from the source"
        if page.chars != len(source.markdown):
            yield f"{where}: chars differs from the source Markdown"
        rebuilt = texts.get(page.page_number, "")
        if rebuilt != source.markdown:
            offset = next(
                (
                    i
                    for i, (a, b) in enumerate(
                        zip(rebuilt, source.markdown, strict=False)
                    )
                    if a != b
                ),
                min(len(rebuilt), len(source.markdown)),
            )
            yield f"{where}: rebuilt text differs from the source at offset {offset}"
