"""Deterministic, layout-aware Markdown cleaning of enriched documents (AFT-006).

Input is a validated enriched checkpoint (schema 2.1). Output is a separate
cleaned checkpoint (schema 2.2). The extraction and enrichment checkpoints are
never modified.

Per page, in this order:

1. **Layout removal.** Selected page-header and page-footer boxes are cut out
   of the *original* page Markdown using their validated offsets. This is the
   only step that uses offsets. Each removal is recorded with its original
   offsets and the exact original text (``RemovedElement``).
2. **Normalization.** ``markdown_normalization.normalize_markdown``: NFC,
   line endings, trailing whitespace, blank-line runs, page edges; code and
   preformatted blocks untouched.

Header/footer removal is **conservative** (AFT-006 C1). Repetition alone never
removes text: a box is removed only when it is recognized page furniture,
backed by enrichment metadata (printed page label, chapter, named section,
publication number, publication date) or by a fixed pattern (blank-page
notice, unreadable U+FFFD-only text). Repetition across pages is supporting
evidence for the publication number and date rules. Everything else is kept
and listed in ``preserved_elements``, as are boxes containing safety words
(warning, caution, danger, NOTE) and all furniture on the pages whose
front-matter evidence supplied the document's identity (cover, title page).

All content is untrusted data. Nothing here interprets, renders, follows or
executes it, and nothing calls a language model. Cleaning is **not** a
prompt-injection defense: instructions embedded in a document survive cleaning
verbatim, by design. That defense belongs to the retrieval and generation
stages.
"""

import hashlib
import logging
import re
import stat
import time
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from backend.ingestion.layout_text import inline_text
from backend.ingestion.markdown_normalization import normalize_markdown
from backend.ingestion.metadata import (
    Chapter,
    DocumentMetadata,
    EnrichedDocument,
    PageMetadata,
    PrintedPage,
    ProtectedPathError,
    PublicationDate,
    SourceMismatchError,
    chapter_from_model,
    chapter_to_dict,
    document_from_model,
    document_to_dict,
    ensure_distinct_paths,
    printed_page_from_model,
    printed_page_to_dict,
)
from backend.ingestion.pdf_extractor import (
    PageText,
    parse_checkpoint_json,
    write_json_atomic,
)
from backend.ingestion.publication_patterns import EXACT_DATE, MONTH_YEAR, parse_date
from backend.ingestion.schema import (
    CHUNKED_SCHEMA_VERSION,
    CLEANED_SCHEMA_VERSION,
    CLEANER_NAME,
    CLEANING_RULES_VERSION,
    CONTEXTUAL_SCHEMA_VERSION,
    ENRICHED_SCHEMA_VERSION,
    PAGE_STATUSES,
    PRESERVATION_REASONS,
    REMOVAL_REASONS,
    SEGMENTED_SCHEMA_VERSION,
    InvalidExtractionFileError,
    PageStatus,
    PreservationReason,
    RemovalReason,
    bounded_text,
    reduction_percent,
    validate_cleaned_checkpoint,
)

logger = logging.getLogger(__name__)

MIN_RUNNING_PAGES = 3
"""A publication number or date in headers/footers must repeat on at least
this many distinct pages before it is treated as running furniture."""

MAX_CLEANING_INPUT_BYTES = 256 * 1024 * 1024
"""Upper bound on a checkpoint file read by this module (enriched input,
cleaned output, existing output). AFT-005 loaders apply no size limit; this
one is enforced before the file is read into memory. ATP 7-22.02's enriched
checkpoint is about 1.5 MB."""

MAX_REPORTED_PROBLEMS = 20

_FURNITURE_CLASSES = ("page-header", "page-footer")
_REPLACEMENT = "\ufffd"
_BLANK_NOTICE = re.compile(r"this page (?:is )?intentionally left blank\.?", re.I)
# Safety words keep a box whatever else matches. "NOTE" only in capitals (the
# doctrinal label); "notes" in running headers such as "Source Notes" is not one.
_SAFETY_WORDS = re.compile(r"\b(?:warning|caution|danger)s?\b", re.I)
_SAFETY_NOTE = re.compile(r"\bNOTES?\b")
_IDENTITY_FIELDS = (
    "title",
    "publication_number",
    "publication_date",
    "publisher",
    "publication_type_name",
)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RemovedElement:
    """A header/footer box removed from the page, for audit."""

    box_index: int
    category: str
    start: int
    """Offset (inclusive) in the **original** page Markdown."""
    end: int
    """Offset (exclusive) in the **original** page Markdown."""
    reason: RemovalReason
    text: str
    """The exact original slice ``markdown[start:end]``, unmodified."""


@dataclass(frozen=True, slots=True)
class PreservedElement:
    """A header/footer box deliberately kept, and why."""

    box_index: int
    category: str
    start: int
    end: int
    reason: PreservationReason


@dataclass(frozen=True, slots=True)
class PageCleaningStats:
    original_chars: int
    cleaned_chars: int
    layout_chars_removed: int
    normalization_chars_removed: int
    """``original - layout - cleaned``; can be negative (NFC may lengthen text)."""
    replacement_characters: int
    """U+FFFD characters in the original page (damaged text layer)."""


@dataclass(frozen=True, slots=True)
class CleanedPage:
    page_number: int
    printed_page: PrintedPage | None
    chapter: Chapter | None
    status: PageStatus
    markdown: str
    """Cleaned Markdown. Original box offsets do **not** apply to it."""
    removed_elements: tuple[RemovedElement, ...]
    preserved_elements: tuple[PreservedElement, ...]
    stats: PageCleaningStats


@dataclass(frozen=True, slots=True)
class CleaningSource:
    """The enriched checkpoint that was cleaned."""

    filename: str
    sha256: str
    """SHA-256 of the exact bytes that were parsed and cleaned."""
    schema_version: str = ENRICHED_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class DocumentCleaningStats:
    original_chars: int
    cleaned_chars: int
    chars_removed: int
    reduction_percent: float
    layout_chars_removed: int
    normalization_chars_removed: int
    removed_elements_by_reason: Mapping[str, int]
    preserved_elements_by_reason: Mapping[str, int]
    pages_by_status: Mapping[str, tuple[int, ...]]
    replacement_characters: int
    pages_with_replacement_characters: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CleanedDocument:
    source: CleaningSource
    document: DocumentMetadata
    """Document identity and provenance, copied unchanged from the source."""
    pages: tuple[CleanedPage, ...]
    stats: DocumentCleaningStats
    rules_version: str = CLEANING_RULES_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Schema 2.2 wire form."""
        stats = self.stats
        return {
            "schema_version": CLEANED_SCHEMA_VERSION,
            "source": {
                "filename": self.source.filename,
                "sha256": self.source.sha256,
                "schema_version": self.source.schema_version,
            },
            "cleaner": {"name": CLEANER_NAME, "rules_version": self.rules_version},
            "total_pages": len(self.pages),
            "document": document_to_dict(self.document),
            "pages": [_page_to_dict(page) for page in self.pages],
            "stats": {
                "original_chars": stats.original_chars,
                "cleaned_chars": stats.cleaned_chars,
                "chars_removed": stats.chars_removed,
                "reduction_percent": stats.reduction_percent,
                "layout_chars_removed": stats.layout_chars_removed,
                "normalization_chars_removed": stats.normalization_chars_removed,
                "removed_elements_by_reason": dict(stats.removed_elements_by_reason),
                "preserved_elements_by_reason": dict(
                    stats.preserved_elements_by_reason
                ),
                "pages_by_status": {
                    status: list(pages)
                    for status, pages in stats.pages_by_status.items()
                },
                "replacement_characters": stats.replacement_characters,
                "pages_with_replacement_characters": list(
                    stats.pages_with_replacement_characters
                ),
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CleanedDocument":
        """Rebuild a cleaned document from its wire form (schema 2.2).

        Validated by ``schema.validate_cleaned_checkpoint``, the same
        validation ``save_cleaned_json`` applies before writing. A valid
        ``source.sha256`` is only well-formed; see
        ``verify_cleaned_against_source``.

        Raises:
            InvalidExtractionFileError: The data is not a valid 2.2 checkpoint.
        """
        model = validate_cleaned_checkpoint(data, error=InvalidExtractionFileError)
        pages = tuple(
            CleanedPage(
                page_number=page.page_number,
                printed_page=printed_page_from_model(page.printed_page),
                chapter=chapter_from_model(page.chapter),
                status=page.status,
                markdown=page.markdown,
                removed_elements=tuple(
                    RemovedElement(
                        box_index=item.box_index,
                        category=item.class_,
                        start=item.pos[0],
                        end=item.pos[1],
                        reason=item.reason,
                        text=item.text,
                    )
                    for item in page.removed_elements
                ),
                preserved_elements=tuple(
                    PreservedElement(
                        box_index=item.box_index,
                        category=item.class_,
                        start=item.pos[0],
                        end=item.pos[1],
                        reason=item.reason,
                    )
                    for item in page.preserved_elements
                ),
                stats=PageCleaningStats(
                    original_chars=page.stats.original_chars,
                    cleaned_chars=page.stats.cleaned_chars,
                    layout_chars_removed=page.stats.layout_chars_removed,
                    normalization_chars_removed=page.stats.normalization_chars_removed,
                    replacement_characters=page.stats.replacement_characters,
                ),
            )
            for page in model.pages
        )
        return cls(
            source=CleaningSource(
                filename=model.source.filename,
                sha256=model.source.sha256,
                schema_version=model.source.schema_version,
            ),
            document=document_from_model(model.document),
            pages=pages,
            stats=_document_stats(pages),
            rules_version=model.cleaner.rules_version,
        )


def _page_to_dict(page: CleanedPage) -> dict[str, Any]:
    stats = page.stats
    return {
        "page_number": page.page_number,
        "printed_page": printed_page_to_dict(page.printed_page),
        "chapter": chapter_to_dict(page.chapter),
        "status": page.status,
        "markdown": page.markdown,
        "removed_elements": [
            {
                "box_index": item.box_index,
                "class": item.category,
                "pos": [item.start, item.end],
                "reason": item.reason,
                "text": item.text,
            }
            for item in page.removed_elements
        ],
        "preserved_elements": [
            {
                "box_index": item.box_index,
                "class": item.category,
                "pos": [item.start, item.end],
                "reason": item.reason,
            }
            for item in page.preserved_elements
        ],
        "stats": {
            "original_chars": stats.original_chars,
            "cleaned_chars": stats.cleaned_chars,
            "layout_chars_removed": stats.layout_chars_removed,
            "normalization_chars_removed": stats.normalization_chars_removed,
            "replacement_characters": stats.replacement_characters,
        },
    }


# ---------------------------------------------------------------------------
# Header/footer classification
# ---------------------------------------------------------------------------

_Decision = (
    tuple[Literal["remove"], RemovalReason]
    | tuple[Literal["preserve"], PreservationReason]
)


@dataclass(frozen=True, slots=True)
class _Context:
    """Document-level evidence, computed once before the page pass."""

    document: DocumentMetadata
    identity_pages: frozenset[int]
    running_pages: Mapping[str, int]
    """Matching key -> number of distinct pages with a header/footer of that text."""


def _match_key(text: str) -> str:
    return text.casefold()


def _build_context(enriched: EnrichedDocument) -> _Context:
    pages_by_key: defaultdict[str, set[int]] = defaultdict(set)
    for page in enriched.extraction.pages:
        for box in page.page_boxes:
            if box.category in _FURNITURE_CLASSES:
                text = inline_text(page.box_text(box))
                if text:
                    pages_by_key[_match_key(text)].add(page.page_number)
    provenance = enriched.document.provenance
    # Only pages that *state* the identity (cover, title page) are protected. A
    # consensus over running headers/footers points at an ordinary page whose
    # furniture is exactly what cleaning removes.
    identity_pages = frozenset(
        page
        for field in _IDENTITY_FIELDS
        if field in provenance
        and not provenance[field].source.endswith("-consensus")
        and (page := provenance[field].page_number) is not None
    )
    return _Context(
        document=enriched.document,
        identity_pages=identity_pages,
        running_pages=MappingProxyType(
            {key: len(pages) for key, pages in pages_by_key.items()}
        ),
    )


def _is_safety_text(text: str) -> bool:
    return bool(_SAFETY_WORDS.search(text) or _SAFETY_NOTE.search(text))


def _is_publication_date(text: str, date: PublicationDate) -> bool:
    """The whole text is a date, and it is the document's publication date."""
    if not (EXACT_DATE.fullmatch(text) or MONTH_YEAR.fullmatch(text)):
        return False
    parsed = parse_date(text)
    return parsed is not None and parsed[0].startswith(date.value)


def _classify_furniture(
    text: str,
    category: str,
    box_index: int,
    meta: PageMetadata,
    context: _Context,
) -> _Decision:
    """Decide whether one non-blank header/footer box is removed or kept.

    ``text`` is the box's ``inline_text`` (matching form). Rules in order; the
    first that applies wins. See the module docstring for the policy.
    """
    label = meta.printed_page
    if label is not None and label.box_index == box_index:
        return ("remove", "printed-page-label")
    if _is_safety_text(text):
        return ("preserve", "safety-content")
    if _REPLACEMENT in text and not text.replace(_REPLACEMENT, "").strip():
        return ("remove", "unreadable-text")
    if meta.page_number in context.identity_pages:
        return ("preserve", "identity-evidence-page")
    if _BLANK_NOTICE.fullmatch(text):
        return ("remove", "blank-page-notice")

    key = _match_key(text)
    chapter = meta.chapter
    if category == "page-header" and chapter is not None:
        title = chapter.title
        if key == f"chapter {chapter.number}" or (
            title is not None and key == _match_key(inline_text(title))
        ):
            return ("remove", "running-chapter-header")
    if (
        category == "page-header"
        and label is not None
        and label.kind == "named"
        and label.prefix is not None
        and key == _match_key(label.prefix)
    ):
        return ("remove", "running-section-header")

    repeated = context.running_pages.get(key, 0) >= MIN_RUNNING_PAGES
    document = context.document
    if (
        repeated
        and document.publication_number is not None
        and key == _match_key(document.publication_number)
    ):
        return ("remove", "running-publication-number")
    if (
        repeated
        and document.publication_date is not None
        and _is_publication_date(text, document.publication_date)
    ):
        return ("remove", "running-publication-date")
    return ("preserve", "unrecognized-furniture")


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


def clean_document(
    enriched: EnrichedDocument, source: CleaningSource
) -> CleanedDocument:
    """Clean every page of ``enriched`` (not modified). Deterministic."""
    context = _build_context(enriched)
    pages = tuple(
        _clean_page(page, meta, context)
        for page, meta in zip(enriched.extraction.pages, enriched.pages, strict=True)
    )
    return CleanedDocument(
        source=source,
        document=enriched.document,
        pages=pages,
        stats=_document_stats(pages),
    )


def _clean_page(page: PageText, meta: PageMetadata, context: _Context) -> CleanedPage:
    original = page.markdown
    if not original.strip():
        return _page(page, meta, "originally-empty", "", (), (), layout=0, damaged=0)

    removed: list[RemovedElement] = []
    preserved: list[PreservedElement] = []
    # Boxes are validated to be in index order with non-overlapping offsets,
    # so index order is offset order.
    for box in sorted(page.page_boxes, key=lambda item: item.index):
        if box.category not in _FURNITURE_CLASSES:
            continue
        raw = page.box_text(box)
        text = inline_text(raw)
        if not text:
            continue  # blank box: left to whitespace normalization
        action, reason = _classify_furniture(
            text, box.category, box.index, meta, context
        )
        if action == "remove":
            removed.append(
                RemovedElement(box.index, box.category, box.start, box.end, reason, raw)
            )
        else:
            preserved.append(
                PreservedElement(box.index, box.category, box.start, box.end, reason)
            )

    kept = original
    for item in reversed(removed):  # descending offsets keep earlier ones valid
        kept = kept[: item.start] + kept[item.end :]
    markdown = normalize_markdown(kept)

    damaged = original.count(_REPLACEMENT)
    if markdown.strip():
        status: PageStatus = "content"
    else:
        reasons = {item.reason for item in removed}
        clean_notice = (
            "blank-page-notice" in reasons
            and "unreadable-text" not in reasons
            and damaged == 0
        )
        status = "intentionally-blank" if clean_notice else "empty-after-cleaning"
    layout = sum(item.end - item.start for item in removed)
    return _page(
        page, meta, status, markdown, removed, preserved, layout=layout, damaged=damaged
    )


def _page(
    page: PageText,
    meta: PageMetadata,
    status: PageStatus,
    markdown: str,
    removed: Sequence[RemovedElement],
    preserved: Sequence[PreservedElement],
    *,
    layout: int,
    damaged: int,
) -> CleanedPage:
    original_chars = len(page.markdown)
    return CleanedPage(
        page_number=page.page_number,
        printed_page=meta.printed_page,
        chapter=meta.chapter,
        status=status,
        markdown=markdown,
        removed_elements=tuple(removed),
        preserved_elements=tuple(preserved),
        stats=PageCleaningStats(
            original_chars=original_chars,
            cleaned_chars=len(markdown),
            layout_chars_removed=layout,
            normalization_chars_removed=original_chars - layout - len(markdown),
            replacement_characters=damaged,
        ),
    )


def _document_stats(pages: Sequence[CleanedPage]) -> DocumentCleaningStats:
    original = sum(page.stats.original_chars for page in pages)
    cleaned = sum(page.stats.cleaned_chars for page in pages)
    layout = sum(page.stats.layout_chars_removed for page in pages)
    removed = Counter(item.reason for page in pages for item in page.removed_elements)
    preserved = Counter(
        item.reason for page in pages for item in page.preserved_elements
    )
    return DocumentCleaningStats(
        original_chars=original,
        cleaned_chars=cleaned,
        chars_removed=original - cleaned,
        reduction_percent=reduction_percent(original, original - cleaned),
        layout_chars_removed=layout,
        normalization_chars_removed=original - cleaned - layout,
        removed_elements_by_reason=MappingProxyType(
            {reason: removed[reason] for reason in REMOVAL_REASONS}
        ),
        preserved_elements_by_reason=MappingProxyType(
            {reason: preserved[reason] for reason in PRESERVATION_REASONS}
        ),
        pages_by_status=MappingProxyType(
            {
                status: tuple(p.page_number for p in pages if p.status == status)
                for status in PAGE_STATUSES
            }
        ),
        replacement_characters=sum(p.stats.replacement_characters for p in pages),
        pages_with_replacement_characters=tuple(
            p.page_number for p in pages if p.stats.replacement_characters
        ),
    )


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def read_bounded_bytes(
    path: str | Path, limit: int = MAX_CLEANING_INPUT_BYTES
) -> bytes:
    """Read a regular file of at most ``limit`` bytes.

    Checked before reading (size from ``stat``) and while reading (at most
    ``limit + 1`` bytes are read), so a file that grows in between, or a
    special file such as a FIFO or device, cannot exhaust memory.

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: Not a regular file, or larger than ``limit``.
    """
    path = Path(path)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise InvalidExtractionFileError([(str(path), "not a regular file")])
    too_large = f"larger than the {limit:,}-byte limit"
    if info.st_size > limit:
        raise InvalidExtractionFileError([(str(path), too_large)])
    with path.open("rb") as file:
        raw = file.read(limit + 1)
    if len(raw) > limit:
        raise InvalidExtractionFileError([(str(path), too_large)])
    return raw


def clean_enriched_file(path: str | Path) -> CleanedDocument:
    """Load an enriched checkpoint (2.1) and clean it.

    The file is read once; the same bytes are hashed (``source.sha256``) and
    parsed, so the recorded hash always describes the content that was cleaned.

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: The file is too large, not JSON, or not a
            valid schema 2.1 checkpoint.
    """
    started = time.perf_counter()
    path = Path(path)
    raw = read_bounded_bytes(path)
    enriched = EnrichedDocument.from_dict(parse_checkpoint_json(raw, str(path)))
    cleaned = clean_document(
        enriched,
        CleaningSource(filename=path.name, sha256=hashlib.sha256(raw).hexdigest()),
    )
    _log_summary(cleaned, time.perf_counter() - started)
    return cleaned


def _log_summary(cleaned: CleanedDocument, seconds: float) -> None:
    """Statistics only: page content is never logged."""
    stats = cleaned.stats
    name = bounded_text(cleaned.source.filename, 120)
    logger.info(
        "Cleaned %s: %d pages, %d -> %d chars (%.2f%% removed: %d layout, %d "
        "normalization), %d elements removed, %d header/footer elements kept, "
        "page status %s (%.2f s)",
        name,
        len(cleaned.pages),
        stats.original_chars,
        stats.cleaned_chars,
        stats.reduction_percent,
        stats.layout_chars_removed,
        stats.normalization_chars_removed,
        sum(stats.removed_elements_by_reason.values()),
        sum(stats.preserved_elements_by_reason.values()),
        {status: len(pages) for status, pages in stats.pages_by_status.items()},
        seconds,
    )
    for number in stats.pages_by_status["empty-after-cleaning"]:
        logger.warning(
            "%s: page %d is empty after cleaning (only furniture or unreadable "
            "text was found)",
            name,
            number,
        )
    if stats.replacement_characters:
        logger.warning(
            "%s: %d U+FFFD replacement characters (damaged text layer) on pages %s",
            name,
            stats.replacement_characters,
            list(stats.pages_with_replacement_characters[:MAX_REPORTED_PROBLEMS]),
        )


def check_output_path(
    output_path: str | Path,
    *,
    protected: Sequence[str | Path | None] = (),
    overwrite: bool = False,
    schema_version: str = CLEANED_SCHEMA_VERSION,
) -> None:
    """Refuse an output path that could destroy anything but a derived checkpoint.

    Refused: a path that is (by resolution, symlink or hard link) one of
    ``protected``; a ``.pdf`` path; a symbolic link; a leftover temporary
    file; a non-regular file; and any existing file unless ``overwrite`` is
    set **and** the file is already a checkpoint of ``schema_version``
    (default: cleaned, schema 2.2; section segmentation passes ``"2.3"``,
    chunking ``"2.4"`` and contextualization ``"2.5"``). So
    an extraction, enrichment or other upstream checkpoint, a PDF or an
    unrelated file is never replaced, whatever its name.

    The file is replaced by an atomic rename, which replaces the directory
    entry only: other hard links to the old file keep the old content.

    Raises:
        ProtectedPathError: The path is refused.
    """
    kind = _CHECKPOINT_KINDS.get(schema_version, f"schema {schema_version}")
    output = Path(output_path)
    ensure_distinct_paths(output, protected)
    if output.suffix.casefold() == ".pdf":
        raise ProtectedPathError(f"refusing to write {output}: it is a .pdf path")
    if output.is_symlink():
        raise ProtectedPathError(f"refusing to write {output}: it is a symbolic link")
    temporary = output.with_name(f".{output.name}.tmp")
    if temporary.exists() or temporary.is_symlink():
        raise ProtectedPathError(
            f"refusing to write {output}: temporary file {temporary} exists "
            "(left over from an interrupted run?); remove it first"
        )
    if not output.exists():
        return
    if not output.is_file():
        raise ProtectedPathError(f"refusing to write {output}: not a regular file")
    if not overwrite:
        raise ProtectedPathError(
            f"refusing to write {output}: it already exists (use --overwrite to "
            f"replace an existing {kind} checkpoint)"
        )
    if not _has_schema_version(output, schema_version):
        raise ProtectedPathError(
            f"refusing to overwrite {output}: it is not a {kind} (schema "
            f"{schema_version}) checkpoint"
        )


# Names used in messages for the checkpoint kinds check_output_path may replace.
_CHECKPOINT_KINDS = {
    CLEANED_SCHEMA_VERSION: "cleaned",
    SEGMENTED_SCHEMA_VERSION: "segmented",
    CHUNKED_SCHEMA_VERSION: "chunked",
    CONTEXTUAL_SCHEMA_VERSION: "contextual",
}


def _has_schema_version(path: Path, schema_version: str) -> bool:
    try:
        data = parse_checkpoint_json(read_bounded_bytes(path), str(path))
    except (OSError, InvalidExtractionFileError):
        return False
    return isinstance(data, dict) and data.get("schema_version") == schema_version


def save_cleaned_json(
    document: CleanedDocument,
    output_path: str | Path,
    *,
    protected: Sequence[str | Path | None] = (),
    overwrite: bool = False,
) -> Path:
    """Validate, then write a cleaned checkpoint atomically.

    ``check_output_path`` runs first; the whole document is validated with
    the rules ``load_cleaned_json`` applies before anything is written; the
    write goes to a temporary sibling renamed into place. Any failure leaves
    an existing file untouched.

    Raises:
        ProtectedPathError: The output path is refused.
        SchemaValidationError: The document is invalid (a bug).
        OSError: The output cannot be written.
    """
    check_output_path(output_path, protected=protected, overwrite=overwrite)
    data = document.to_dict()
    validate_cleaned_checkpoint(data)
    path = write_json_atomic(data, output_path)
    logger.info("Wrote cleaned JSON: %s", path)
    return path


def load_cleaned_json(path: str | Path) -> CleanedDocument:
    """Load and validate a cleaned checkpoint (schema 2.2).

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: Too large, not JSON, or not valid 2.2.
    """
    return CleanedDocument.from_dict(
        parse_checkpoint_json(read_bounded_bytes(path), str(path))
    )


# ---------------------------------------------------------------------------
# Verification against the source
# ---------------------------------------------------------------------------


def verify_cleaned_against_source(
    cleaned: CleanedDocument, enriched_path: str | Path
) -> None:
    """Check a cleaned document against the enriched file it claims to come from.

    Schema validation only proves ``source.sha256`` is well formed. This
    proves it: the file's SHA-256 must match, every removed and preserved
    element must match a box of the same index, class and offsets, every
    removed text must equal the original slice exactly, and cleaning the
    source again must give an identical result.

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: The file is not a valid 2.1 checkpoint.
        SourceMismatchError: The cleaned document does not match the file.
    """
    path = Path(enriched_path)
    raw = read_bounded_bytes(path)
    sha256 = hashlib.sha256(raw).hexdigest()
    if sha256 != cleaned.source.sha256:
        raise SourceMismatchError(
            f"{path.name}: SHA-256 {sha256[:12]}... does not match the recorded "
            f"source {cleaned.source.sha256[:12]}..."
        )
    enriched = EnrichedDocument.from_dict(parse_checkpoint_json(raw, str(path)))
    problems = list(_record_problems(cleaned, enriched))
    if not problems and clean_document(enriched, cleaned.source) != cleaned:
        problems.append("cleaning the source again gives a different result")
    if problems:
        shown = "; ".join(problems[:MAX_REPORTED_PROBLEMS])
        more = len(problems) - MAX_REPORTED_PROBLEMS
        suffix = f"; ... and {more} more" if more > 0 else ""
        raise SourceMismatchError(bounded_text(f"{path.name}: {shown}{suffix}", 2000))


def _record_problems(
    cleaned: CleanedDocument, enriched: EnrichedDocument
) -> Iterator[str]:
    sources = enriched.extraction.pages
    if len(sources) != len(cleaned.pages):
        yield f"{len(cleaned.pages)} cleaned pages but the source has {len(sources)}"
        return
    for page, source in zip(cleaned.pages, sources, strict=True):
        where = f"page {page.page_number}"
        if page.stats.original_chars != len(source.markdown):
            yield f"{where}: original_chars differs from the source Markdown"
        elements: list[RemovedElement | PreservedElement] = [
            *page.removed_elements,
            *page.preserved_elements,
        ]
        for element in elements:
            box_where = f"{where} box {element.box_index}"
            if element.box_index >= len(source.page_boxes):
                yield f"{box_where}: no such box in the source"
                continue
            box = source.page_boxes[element.box_index]
            if (box.category, box.start, box.end) != (
                element.category,
                element.start,
                element.end,
            ):
                yield f"{box_where}: class or offsets differ from the source box"
            elif (
                isinstance(element, RemovedElement)
                and source.box_text(box) != element.text
            ):
                yield f"{box_where}: removed text differs from the original slice"
