"""Strict validation of ingestion checkpoints at the file boundary (AFT-005).

These checkpoint formats exist:

* schema **2.0**: extraction output (``pdf_extractor.save_extraction_json``);
* schema **2.1**: 2.0 plus metadata enrichment (``metadata.save_enriched_json``);
* schema **2.2**: cleaned page Markdown (``cleaning.save_cleaned_json``, AFT-006);
* schema **2.3**: hierarchical sections (``segmentation``, AFT-007);
* schema **2.4**: section-aware chunks (``chunking``, AFT-008).

``validate_checkpoint`` validates 2.0 and 2.1 and ``validate_cleaned_checkpoint``
validates 2.2. Every loader *and* every saver calls its validator, so a
checkpoint that can be written can always be read back (C1).

Validation has two phases (C2):

1. **Structure** (Pydantic, strict): types, required keys, no unknown keys,
   finite numbers, value ranges. Pydantic reports every field error it finds.
2. **Consistency** (plain functions): page numbering, box order and offsets,
   TOC ranges, identifier/edition/fingerprint agreement, label and chapter
   agreement. Every problem is collected rather than stopping at the first.

Phase 2 needs a structurally valid document, so it runs only when phase 1
passes; the error message then says so. The error list is therefore what
validation *found*, not a proof that nothing else is wrong.

The Pydantic models mirror the JSON wire format only. The application keeps
using the immutable dataclasses in ``pdf_extractor`` and ``metadata``; loaders
convert validated models into them.
"""

import bisect
import hashlib
import itertools
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePath
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    TypeAdapter,
    ValidationError,
)

from backend.ingestion.chunking_strategies import (
    CONFIG_ID_HEX_CHARS,
    MAX_SEPARATORS,
    config_id,
    config_problems,
    fixed_ranges,
    sliding_ranges,
)
from backend.ingestion.markdown_headings import LINE_ENDING, parse_atx_heading
from backend.ingestion.markdown_normalization import normalize_markdown
from backend.ingestion.publication_patterns import (
    PUBLICATION_TYPE_NAMES,
    parse_label,
    parse_publication_number,
    slugify_identifier,
)

EXTRACTION_SCHEMA_VERSION = "2.0"
ENRICHED_SCHEMA_VERSION = "2.1"
SUPPORTED_SCHEMA_VERSIONS = (EXTRACTION_SCHEMA_VERSION, ENRICHED_SCHEMA_VERSION)

MAX_REPORTED_ERRORS = 20
"""How many problems an error message lists; the rest are counted."""

MAX_LOCATION_CHARS = 120
MAX_MESSAGE_CHARS = 300
"""Upper bounds for one reported location and message (L-1). Checkpoints are
untrusted: a key or value may be megabytes long or contain control characters."""

# Control characters (C0, DEL, C1), Unicode line/paragraph separators and lone
# surrogates: escaped in error messages so they cannot break log lines.
_UNPRINTABLE = re.compile("[\x00-\x1f\x7f-\x9f  \ud800-\udfff]")
_SURROGATE = re.compile("[\ud800-\udfff]")


def _escape(match: re.Match[str]) -> str:
    code = ord(match.group())
    return f"\\x{code:02x}" if code < 0x100 else f"\\u{code:04x}"


def bounded_text(text: str, limit: int) -> str:
    """Escape unprintable characters in ``text`` and cut it to ``limit`` chars."""
    escaped = _UNPRINTABLE.sub(_escape, text[:limit])
    if len(text) > limit or len(escaped) > limit:
        return f"{escaped[:limit]}...[truncated]"
    return escaped


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SchemaValidationError(ValueError):
    """Checkpoint content violates the schema.

    ``problems`` holds ``(location, message)`` pairs, in the order found;
    ``total`` counts all of them (the message lists at most 20). Each location
    and message is stored already bounded and escaped (``bounded_text``), so
    untrusted content can neither flood nor break logs.

    Pickling is not supported (deferred, L-4): an unpickled error repeats its
    heading in the message.
    """

    def __init__(
        self,
        problems: Sequence[tuple[str, str]] | str,
        *,
        consistency_checked: bool = True,
        heading: str = "Invalid extraction data",
    ) -> None:
        if isinstance(problems, str):  # plain message, as before AFT-005
            problems = [("", problems)]
        self.problems = tuple(
            (
                bounded_text(location, MAX_LOCATION_CHARS),
                bounded_text(message, MAX_MESSAGE_CHARS),
            )
            for location, message in problems
        )
        self.total = len(self.problems)
        self.consistency_checked = consistency_checked
        super().__init__(self._format(heading))

    def _format(self, heading: str) -> str:
        noun = "problem" if self.total == 1 else "problems"
        suffix = (
            ""
            if self.consistency_checked
            else ("; consistency checks not run until these are fixed")
        )
        lines = [f"{heading} ({self.total} {noun} found{suffix}):"]
        lines += [
            f"  {location}: {message}" if location else f"  {message}"
            for location, message in self.problems[:MAX_REPORTED_ERRORS]
        ]
        if self.total > MAX_REPORTED_ERRORS:
            lines.append(f"  ... and {self.total - MAX_REPORTED_ERRORS} more")
        return "\n".join(lines)


class InvalidExtractionFileError(SchemaValidationError):
    """A checkpoint file could not be loaded (invalid JSON, version or content).

    Raised by every loader. Subclasses ``SchemaValidationError`` and so
    ``ValueError``, so existing ``except`` clauses keep working.
    """


# ---------------------------------------------------------------------------
# Wire models (structure)
# ---------------------------------------------------------------------------


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank (whitespace only)")
    return value


def _trimmed(value: str) -> str:
    if value != value.strip():
        raise ValueError("must not have leading or trailing whitespace")
    return value


def _file_name(value: str) -> str:
    if "/" in value or "\\" in value:
        raise ValueError("must be a file name, not a path (contains '/' or '\\')")
    if value in (".", "..") or "\x00" in value:
        raise ValueError("is not a valid file name")
    return value


# Validators check values; they never rewrite them (no silent normalization).
NonBlankStr = Annotated[str, Field(min_length=1), AfterValidator(_not_blank)]
"""Required identifiers and labels: at least one non-whitespace character."""
TrimmedStr = Annotated[NonBlankStr, AfterValidator(_trimmed)]
FileName = Annotated[NonBlankStr, AfterValidator(_file_name)]
"""A bare file name: no '/' or '\\' separators, not '.' or '..'."""
# Free text (Markdown, TOC titles, warnings, provenance raw text, embedded
# metadata values) stays unrestricted: blank or empty values are legitimate.


class _Strict(BaseModel):
    # strict: no coercion ("1" is not 1, true is not 1); forbid: unknown or
    # misspelled keys are errors; allow_inf_nan=False: NaN/inf are rejected.
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )


class LayoutBoxModel(_Strict):
    index: NonNegativeInt
    class_: NonBlankStr = Field(alias="class")
    bbox: list[float] = Field(min_length=4, max_length=4)
    pos: list[NonNegativeInt] = Field(min_length=2, max_length=2)


class TocItemModel(_Strict):
    level: PositiveInt
    title: str
    page_number: PositiveInt


class ExtractorModel(_Strict):
    name: NonBlankStr
    version: NonBlankStr
    ocr_enabled: bool


class PageV20(_Strict):
    page_number: PositiveInt
    markdown: str
    toc_items: list[TocItemModel]
    page_boxes: list[LayoutBoxModel]


class PrintedPageModel(_Strict):
    label: TrimmedStr  # exactly as printed; never padded
    kind: Literal["roman", "arabic", "chapter", "appendix", "named"]
    prefix: NonBlankStr | None
    number: PositiveInt
    source: Literal["page-footer", "page-header"] | None
    box_index: NonNegativeInt | None


class ChapterModel(_Strict):
    number: PositiveInt
    title: NonBlankStr | None
    method: Literal["printed-label", "heading-sequence"]
    inferred: bool
    title_page_number: PositiveInt | None


class PageV21(PageV20):
    printed_page: PrintedPageModel | None
    chapter: ChapterModel | None


class FingerprintModel(_Strict):
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    verified: bool
    basis: Literal["supplied-pdf", "same-run", "extraction-record"]


class PublicationDateModel(_Strict):
    value: str
    precision: Literal["day", "month"]


class ProvenanceModel(_Strict):
    source: NonBlankStr
    page_number: PositiveInt | None
    raw: str | None


class DocumentModel(_Strict):
    document_id: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    edition_id: NonBlankStr
    filename: FileName
    total_pages: PositiveInt
    source_fingerprint: FingerprintModel | None
    source_url: NonBlankStr | None
    title: NonBlankStr | None
    publication_number: NonBlankStr | None
    publication_type: NonBlankStr | None
    publication_type_name: NonBlankStr | None
    publication_date: PublicationDateModel | None
    publisher: NonBlankStr | None
    provenance: dict[str, ProvenanceModel]
    warnings: list[str]


class _CheckpointBase(_Strict):
    """Fields shared by every checkpoint version (C3: no field is overridden)."""

    filename: FileName
    total_pages: PositiveInt
    extractor: ExtractorModel
    metadata: dict[str, str | None]
    """Free-form embedded PDF metadata: any keys, string or null values."""


class ExtractionFileV20(_CheckpointBase):
    schema_version: Literal["2.0"]
    pages: list[PageV20]


class EnrichedFileV21(_CheckpointBase):
    schema_version: Literal["2.1"]
    document: DocumentModel
    pages: list[PageV21]


Checkpoint = ExtractionFileV20 | EnrichedFileV21

_CHECKPOINT = TypeAdapter(Annotated[Checkpoint, Field(discriminator="schema_version")])

# Document fields that may carry provenance (see metadata.DocumentMetadata).
_PROVENANCE_FIELDS = frozenset(
    {
        "document_id",
        "edition_id",
        "title",
        "publication_number",
        "publication_type",
        "publication_type_name",
        "publication_date",
        "publisher",
        "source_url",
    }
)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def validate_checkpoint(
    data: object,
    *,
    error: type[SchemaValidationError] = SchemaValidationError,
) -> Checkpoint:
    """Validate a parsed checkpoint (schema 2.0 or 2.1) and return its model.

    Used for both reading and writing. Raises ``error`` (a
    ``SchemaValidationError`` subclass) listing the problems found.

    Input contract: the top level may be any ``Mapping`` (it is copied into a
    ``dict``). Nested values must be JSON types exactly as ``json.loads`` or
    ``to_dict`` produce them (``dict``, ``list``, ``str``, ``int``, ``float``,
    ``bool``, ``None``); anything else is reported with its location.
    """
    if not isinstance(data, Mapping):
        raise error([("", f"expected a JSON object, got {type(data).__name__}")])
    data = dict(data)  # strict validation accepts only a real dict (L-3)
    version = data.get("schema_version")
    if version is None:
        raise error(
            [
                (
                    "schema_version",
                    "missing: this looks like an extraction from before schema "
                    "2.0; regenerate it with the current extractor",
                )
            ]
        )
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise error(
            [
                (
                    "schema_version",
                    f"unsupported schema_version {version!r} "
                    f"(supported: {', '.join(SUPPORTED_SCHEMA_VERSIONS)})",
                )
            ]
        )

    # Lone surrogates are legal in JSON escapes and Python strings but cannot
    # be encoded as UTF-8, so such a checkpoint could be loaded but never
    # saved (M-3). Checked across all keys and values, alongside phase 1.
    problems = list(_surrogate_problems(data)) if _may_contain_surrogate(data) else []
    try:
        model = _CHECKPOINT.validate_python(data)
    except ValidationError as exc:
        problems += [
            (_location(item["loc"], tagged=True), item["msg"])
            for item in exc.errors(include_url=False)
        ]
        raise error(problems, consistency_checked=False) from exc

    problems += _consistency_problems(model)
    if problems:
        raise error(problems)
    return model


# ---------------------------------------------------------------------------
# Consistency checks (phase 2)
# ---------------------------------------------------------------------------

Problem = tuple[str, str]

# A path through the raw data, built as a linked list (parent, key) so that no
# location string is created unless a problem is actually found.
_Path = tuple["_Path", str | int] | None


def _may_contain_surrogate(data: object) -> bool:
    """Fast pre-check: one C-level serialization and one regex search.

    The precise walk below is pure Python (about 40 ms on ATP 7-22.02), so it
    runs only when this finds a surrogate, or when ``data`` is not plain JSON
    data and the walk must decide.
    """
    try:
        text = json.dumps(data, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):
        return True
    return _SURROGATE.search(text) is not None


def _surrogate_problems(data: object) -> Iterator[Problem]:
    """Report every key or string value containing a lone surrogate.

    Iterative (no recursion limit) and in document order; covers unknown keys
    and the free-form metadata mapping too.
    """
    message = "contains a lone surrogate (invalid Unicode; cannot be saved as UTF-8)"
    stack: list[tuple[_Path, object]] = [(None, data)]
    while stack:
        path, value = stack.pop()
        if isinstance(value, str):
            if _SURROGATE.search(value):
                yield _location(_unlink(path)), message
        elif isinstance(value, Mapping):
            items = list(value.items())
            for key, _ in items:
                if isinstance(key, str) and _SURROGATE.search(key):
                    yield _location(_unlink(path)) or "<root>", f"key {key!r} {message}"
            stack.extend(((path, key), item) for key, item in reversed(items))
        elif isinstance(value, list | tuple):
            stack.extend(
                ((path, index), item)
                for index, item in reversed(list(enumerate(value)))
            )


def _unlink(path: _Path) -> list[str | int]:
    parts: list[str | int] = []
    while path is not None:
        path, key = path
        parts.append(key)
    return parts[::-1]


def _consistency_problems(model: Checkpoint) -> Iterator[Problem]:
    yield from _page_sequence_problems(model)
    for index, page in enumerate(model.pages):
        yield from _page_problems(model, index, page)
    if isinstance(model, EnrichedFileV21):
        yield from _document_problems(model.document, model.filename, model.total_pages)


def _page_sequence_problems(
    model: "Checkpoint | CleanedFileV22",
) -> Iterator[Problem]:
    """Pages must be numbered 1..n in order, with n == total_pages.

    Works only over the pages actually present: nothing is allocated from the
    declared ``total_pages``, which may be arbitrarily large in a malformed
    file (C6). The caller's error message caps how many problems are shown.
    """
    if model.total_pages != len(model.pages):
        yield (
            "total_pages",
            f"total_pages is {model.total_pages} but {len(model.pages)} pages present",
        )
    first_seen: dict[int, int] = {}  # page_number -> first index; <= len(pages)
    per_page: list[Problem] = []
    for index, page in enumerate(model.pages):
        number = page.page_number
        location = f"{_page_location(index)}.page_number"
        if number in first_seen:
            per_page.append(
                (
                    location,
                    f"duplicate page_number {number} "
                    f"(first at {_page_location(first_seen[number])})",
                )
            )
            continue
        first_seen[number] = index
        if number != index + 1:
            per_page.append((location, f"expected page {index + 1}, got page {number}"))
    # Gaps among 1..len(pages) (bounded by the pages present, never total_pages).
    # Reported before the per-page details so it stays visible in a capped list.
    missing = [n for n in range(1, len(model.pages) + 1) if n not in first_seen]
    if missing:
        shown = ", ".join(map(str, missing[:MAX_REPORTED_ERRORS]))
        more = (
            f" and {len(missing) - MAX_REPORTED_ERRORS} more"
            if len(missing) > MAX_REPORTED_ERRORS
            else ""
        )
        yield "pages", f"missing page numbers: {shown}{more}"
    yield from per_page


def _page_problems(model: Checkpoint, index: int, page: PageV20) -> Iterator[Problem]:
    where = _page_location(index)
    length = len(page.markdown)
    previous_end = 0
    for position, box in enumerate(page.page_boxes):
        box_where = f"{where}.page_boxes[{position}]"
        if box.index != position:
            yield f"{box_where}.index", f"index {box.index} at position {position}"
        x0, y0, x1, y1 = box.bbox
        if x0 > x1 or y0 > y1:
            yield (
                f"{box_where}.bbox",
                f"bbox {box.bbox} is not ordered (need x0 <= x1 and y0 <= y1)",
            )
        start, end = box.pos
        if not start <= end <= length:
            # Not used as the overlap baseline: one bad box must not make every
            # later, valid box look overlapping (L-2).
            yield (
                f"{box_where}.pos",
                f"offsets {box.pos} outside Markdown of length {length}",
            )
            continue
        if start < previous_end:
            yield (
                f"{box_where}.pos",
                f"offsets {box.pos} overlap the previous box (ends at {previous_end})",
            )
        previous_end = max(previous_end, end)
    for position, item in enumerate(page.toc_items):
        if item.page_number > model.total_pages:
            yield (
                f"{where}.toc_items[{position}].page_number",
                f"page {item.page_number} exceeds total_pages {model.total_pages}",
            )
    if isinstance(page, PageV21):
        yield from _printed_page_problems(where, page)
        yield from _chapter_problems(where, page, model.total_pages)


def _label_problems(location: str, label: PrintedPageModel) -> Iterator[Problem]:
    if parse_label(label.label) != (label.kind, label.prefix, label.number):
        yield (
            location,
            f"kind/prefix/number ({label.kind!r}, {label.prefix!r}, {label.number}) "
            f"do not match label {label.label!r}",
        )
    if (label.source is None) != (label.box_index is None):
        yield location, "source and box_index must both be set or both be null"


def _printed_page_problems(where: str, page: PageV21) -> Iterator[Problem]:
    label = page.printed_page
    if label is None:
        return
    location = f"{where}.printed_page"
    yield from _label_problems(location, label)
    if label.box_index is not None and label.source is not None:
        boxes = page.page_boxes
        if label.box_index >= len(boxes):
            yield (
                f"{location}.box_index",
                f"box {label.box_index} does not exist (page has {len(boxes)} boxes)",
            )
        elif boxes[label.box_index].class_ != label.source:
            yield (
                f"{location}.box_index",
                f"box {label.box_index} is {boxes[label.box_index].class_!r}, "
                f"not {label.source!r}",
            )


def _chapter_problems(
    where: str, page: "PageV21 | CleanedPageModel", total_pages: int
) -> Iterator[Problem]:
    chapter = page.chapter
    if chapter is None:
        return
    location = f"{where}.chapter"
    if chapter.inferred != (chapter.method == "heading-sequence"):
        yield (
            location,
            f"method {chapter.method!r} requires inferred="
            f"{chapter.method == 'heading-sequence'}",
        )
    if (chapter.title is None) != (chapter.title_page_number is None):
        yield location, "title and title_page_number must both be set or both be null"
    if (
        chapter.title_page_number is not None
        and chapter.title_page_number > total_pages
    ):
        yield (
            f"{location}.title_page_number",
            f"page {chapter.title_page_number} exceeds total_pages {total_pages}",
        )
    if chapter.method == "printed-label":
        label = page.printed_page
        if (
            label is None
            or label.kind != "chapter"
            or label.prefix != str(chapter.number)
        ):
            shown = label.label if label else None
            yield (
                location,
                f"printed-label chapter {chapter.number} needs a printed label "
                f"'{chapter.number}-N', got {shown!r}",
            )


def _document_problems(
    doc: DocumentModel, filename: str, total_pages: int
) -> Iterator[Problem]:
    """Document block checks shared by schemas 2.1 and 2.2.

    ``filename`` and ``total_pages`` are the checkpoint's own values the block
    must agree with.
    """
    if doc.filename != filename:
        yield (
            "document.filename",
            f"{doc.filename!r} differs from filename {filename!r}",
        )
    if doc.total_pages != total_pages:
        yield (
            "document.total_pages",
            f"{doc.total_pages} differs from total_pages {total_pages}",
        )

    # Identity: the same derivation rules metadata.py uses to produce them.
    if doc.publication_number is not None:
        parsed = parse_publication_number(doc.publication_number)
        if parsed is None or parsed[1] != doc.publication_number:
            yield (
                "document.publication_number",
                f"{doc.publication_number!r} is not a canonical publication number",
            )
        else:
            if doc.publication_type != parsed[0]:
                yield (
                    "document.publication_type",
                    f"{doc.publication_type!r} does not match publication number "
                    f"{doc.publication_number!r}",
                )
            expected_id = slugify_identifier(doc.publication_number)
            if doc.document_id != expected_id:
                yield (
                    "document.document_id",
                    f"{doc.document_id!r} should be {expected_id!r} "
                    f"(from {doc.publication_number!r})",
                )
    else:
        if doc.publication_type is not None:
            yield "document.publication_type", "set without a publication_number"
        expected_id = slugify_identifier(PurePath(filename).stem)
        if doc.document_id != expected_id:
            yield (
                "document.document_id",
                f"{doc.document_id!r} should be {expected_id!r} (from the filename)",
            )

    expected_name = PUBLICATION_TYPE_NAMES.get(doc.publication_type or "")
    if (
        expected_name is not None
        and doc.publication_type_name is not None
        and doc.publication_type_name.casefold() != expected_name.casefold()
    ):
        yield (
            "document.publication_type_name",
            f"{doc.publication_type_name!r} contradicts publication type "
            f"{doc.publication_type!r} ({expected_name!r})",
        )

    if doc.publication_date is not None:
        yield from _date_problems(doc.publication_date)
    fingerprint = doc.source_fingerprint
    if doc.publication_date is not None:
        suffix = doc.publication_date.value
    elif fingerprint is not None:
        suffix = f"sha256:{fingerprint.sha256[:12]}"
    else:
        suffix = "unknown"
    if doc.edition_id != f"{doc.document_id}@{suffix}":
        yield (
            "document.edition_id",
            f"{doc.edition_id!r} should be {doc.document_id + '@' + suffix!r}",
        )

    if fingerprint is not None and fingerprint.verified:
        # M-2: verification means "matches a fingerprint recorded at extraction
        # time", but schemas 2.0 and 2.1 record none, so nothing in the file
        # can substantiate the claim. verified=false stays valid for every
        # basis, including extraction-record.
        yield (
            "document.source_fingerprint.verified",
            "verified=true is not supported: schema 2.0/2.1 checkpoints record no "
            "extraction fingerprint that could substantiate it",
        )
    if doc.source_url is not None:
        url = urlparse(doc.source_url)
        if url.scheme not in ("http", "https") or not url.netloc:
            yield "document.source_url", f"{doc.source_url!r} is not an http(s) URL"

    for field, provenance in doc.provenance.items():
        if field not in _PROVENANCE_FIELDS:
            yield f"document.provenance.{field}", "not a document field"
        if provenance.page_number is not None and provenance.page_number > total_pages:
            yield (
                f"document.provenance.{field}.page_number",
                f"page {provenance.page_number} exceeds total_pages {total_pages}",
            )


def _date_problems(date: PublicationDateModel) -> Iterator[Problem]:
    pattern = "%Y-%m-%d" if date.precision == "day" else "%Y-%m"
    try:
        valid = datetime.strptime(date.value, pattern).strftime(pattern) == date.value
    except ValueError:
        valid = False
    if not valid:
        expected = "YYYY-MM-DD" if date.precision == "day" else "YYYY-MM"
        yield (
            "document.publication_date.value",
            f"{date.value!r} is not a valid {expected} date for precision "
            f"{date.precision!r}",
        )


# ---------------------------------------------------------------------------
# Schema 2.2: cleaned checkpoint (AFT-006)
# ---------------------------------------------------------------------------
#
# A separate checkpoint, not a superset of 2.1: it holds cleaned page Markdown
# plus an audit of what was removed, and refers to its 2.1 source by SHA-256.
# It is deliberately not part of the 2.0/2.1 union above, so
# ``validate_checkpoint`` and every 2.0/2.1 loader keep rejecting it.

CLEANED_SCHEMA_VERSION = "2.2"
CLEANING_RULES_VERSION = "1"
CLEANER_NAME = "backend.ingestion.cleaning"

RemovalReason = Literal[
    "printed-page-label",
    "unreadable-text",
    "blank-page-notice",
    "running-chapter-header",
    "running-section-header",
    "running-publication-number",
    "running-publication-date",
]
PreservationReason = Literal[
    "safety-content",
    "identity-evidence-page",
    "unrecognized-furniture",
]
PageStatus = Literal[
    "content",
    "originally-empty",
    "intentionally-blank",
    "empty-after-cleaning",
]
REMOVAL_REASONS: tuple[str, ...] = RemovalReason.__args__
PRESERVATION_REASONS: tuple[str, ...] = PreservationReason.__args__
PAGE_STATUSES: tuple[str, ...] = PageStatus.__args__
_HEADER_ONLY_REASONS = frozenset({"running-chapter-header", "running-section-header"})
_REPLACEMENT_CHARACTER = "\ufffd"

_Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_Offsets = Annotated[list[NonNegativeInt], Field(min_length=2, max_length=2)]
_FurnitureClass = Literal["page-header", "page-footer"]


class CleaningSourceModel(_Strict):
    filename: FileName
    """File name (not path) of the 2.1 checkpoint that was cleaned."""
    sha256: _Sha256
    """SHA-256 of that file's bytes. Validation checks only its format; use
    ``cleaning.verify_cleaned_against_source`` to check it against a file."""
    schema_version: Literal["2.1"]


class CleanerModel(_Strict):
    name: Literal["backend.ingestion.cleaning"]
    rules_version: Literal["1"]


class RemovedElementModel(_Strict):
    box_index: NonNegativeInt
    class_: _FurnitureClass = Field(alias="class")
    pos: _Offsets
    """``[start, end)`` in the **original** (2.1) page Markdown."""
    reason: RemovalReason
    text: str
    """The exact original Markdown slice ``markdown[start:end]``."""


class PreservedElementModel(_Strict):
    box_index: NonNegativeInt
    class_: _FurnitureClass = Field(alias="class")
    pos: _Offsets
    reason: PreservationReason


class PageCleaningStatsModel(_Strict):
    original_chars: NonNegativeInt
    cleaned_chars: NonNegativeInt
    layout_chars_removed: NonNegativeInt
    normalization_chars_removed: int
    """original - layout - cleaned; may be negative (NFC can lengthen text)."""
    replacement_characters: NonNegativeInt
    """U+FFFD characters in the original page Markdown."""


class CleanedPageModel(_Strict):
    page_number: PositiveInt
    printed_page: PrintedPageModel | None
    chapter: ChapterModel | None
    status: PageStatus
    markdown: str
    removed_elements: list[RemovedElementModel]
    preserved_elements: list[PreservedElementModel]
    stats: PageCleaningStatsModel


class CleanedDocumentStatsModel(_Strict):
    original_chars: NonNegativeInt
    cleaned_chars: NonNegativeInt
    chars_removed: int
    reduction_percent: float
    layout_chars_removed: NonNegativeInt
    normalization_chars_removed: int
    removed_elements_by_reason: dict[RemovalReason, NonNegativeInt]
    preserved_elements_by_reason: dict[PreservationReason, NonNegativeInt]
    pages_by_status: dict[PageStatus, list[PositiveInt]]
    replacement_characters: NonNegativeInt
    pages_with_replacement_characters: list[PositiveInt]


class CleanedFileV22(_Strict):
    schema_version: Literal["2.2"]
    source: CleaningSourceModel
    cleaner: CleanerModel
    total_pages: PositiveInt
    document: DocumentModel
    pages: list[CleanedPageModel]
    stats: CleanedDocumentStatsModel


def reduction_percent(original: int, removed: int) -> float:
    """Share of characters removed, in percent, rounded to 2 decimals."""
    return round(100 * removed / original, 2) if original else 0.0


def validate_cleaned_checkpoint(
    data: object,
    *,
    error: type[SchemaValidationError] = SchemaValidationError,
) -> CleanedFileV22:
    """Validate a parsed cleaned checkpoint (schema 2.2) and return its model.

    Used for both reading and writing (``cleaning.load_cleaned_json`` and
    ``cleaning.save_cleaned_json``), so whatever can be written can be read.
    Same two phases as ``validate_checkpoint``: strict structure, then
    consistency (page numbering, element offsets and overlaps, status rules,
    statistics arithmetic, canonical Markdown, document identity).

    Consistency is checked *within* the file. Whether ``source.sha256`` and the
    removal records match a real 2.1 file is a separate check that needs that
    file: ``cleaning.verify_cleaned_against_source``.
    """
    if not isinstance(data, Mapping):
        raise error([("", f"expected a JSON object, got {type(data).__name__}")])
    data = dict(data)
    version = data.get("schema_version")
    if version != CLEANED_SCHEMA_VERSION:
        hint = (
            "; this is an extraction or enriched checkpoint, not a cleaned one"
            if version in SUPPORTED_SCHEMA_VERSIONS
            else ""
        )
        raise error(
            [
                (
                    "schema_version",
                    f"expected {CLEANED_SCHEMA_VERSION!r}, got {version!r}{hint}",
                )
            ]
        )
    problems = list(_surrogate_problems(data)) if _may_contain_surrogate(data) else []
    try:
        model = CleanedFileV22.model_validate(data)
    except ValidationError as exc:
        problems += [
            (_location(item["loc"]), item["msg"])
            for item in exc.errors(include_url=False)
        ]
        raise error(problems, consistency_checked=False) from exc

    problems += _cleaned_problems(model)
    if problems:
        raise error(problems)
    return model


def _cleaned_problems(model: CleanedFileV22) -> Iterator[Problem]:
    yield from _page_sequence_problems(model)
    yield from _document_problems(
        model.document, model.document.filename, model.total_pages
    )
    for index, page in enumerate(model.pages):
        yield from _cleaned_page_problems(model, index, page)
    yield from _cleaned_stats_problems(model)


def _cleaned_page_problems(
    model: CleanedFileV22, index: int, page: CleanedPageModel
) -> Iterator[Problem]:
    where = _page_location(index)
    stats = page.stats
    if page.printed_page is not None:
        yield from _label_problems(f"{where}.printed_page", page.printed_page)
    yield from _chapter_problems(where, page, model.total_pages)
    yield from _element_problems(where, page)

    if stats.cleaned_chars != len(page.markdown):
        yield (
            f"{where}.stats.cleaned_chars",
            f"{stats.cleaned_chars} but the Markdown has {len(page.markdown)} chars",
        )
    removed_chars = sum(len(item.text) for item in page.removed_elements)
    if stats.layout_chars_removed != removed_chars:
        yield (
            f"{where}.stats.layout_chars_removed",
            f"{stats.layout_chars_removed} but removed elements total {removed_chars}",
        )
    expected = stats.original_chars - stats.layout_chars_removed - stats.cleaned_chars
    if stats.normalization_chars_removed != expected:
        yield (
            f"{where}.stats.normalization_chars_removed",
            f"{stats.normalization_chars_removed}, expected {expected} "
            "(original - layout - cleaned)",
        )
    replacement = page.markdown.count(_REPLACEMENT_CHARACTER) + sum(
        item.text.count(_REPLACEMENT_CHARACTER) for item in page.removed_elements
    )
    if stats.replacement_characters != replacement:
        yield (
            f"{where}.stats.replacement_characters",
            f"{stats.replacement_characters}, but the cleaned Markdown and removed "
            f"text hold {replacement}",
        )
    if normalize_markdown(page.markdown) != page.markdown:
        yield (
            f"{where}.markdown",
            "is not in normalized form (edited after cleaning?)",
        )
    yield from _status_problems(where, page)


def _element_problems(where: str, page: CleanedPageModel) -> Iterator[Problem]:
    original = page.stats.original_chars
    seen: dict[int, str] = {}
    spans: list[tuple[int, int, str]] = []
    for kind, elements in (
        ("removed_elements", page.removed_elements),
        ("preserved_elements", page.preserved_elements),
    ):
        previous_start = -1
        for position, element in enumerate(elements):
            location = f"{where}.{kind}[{position}]"
            start, end = element.pos
            if element.box_index in seen:
                yield (
                    f"{location}.box_index",
                    f"box {element.box_index} already listed in {seen[element.box_index]}",
                )
            seen.setdefault(element.box_index, kind)
            if not start < end <= original:
                yield (
                    f"{location}.pos",
                    f"offsets {element.pos} empty or outside original Markdown of "
                    f"length {original}",
                )
                continue
            if start < previous_start:
                yield f"{location}.pos", "elements are not in offset order"
            previous_start = start
            spans.append((start, end, location))
    for element_position, removed in enumerate(page.removed_elements):
        location = f"{where}.removed_elements[{element_position}]"
        start, end = removed.pos
        if len(removed.text) != end - start:
            yield (
                f"{location}.text",
                f"has {len(removed.text)} chars but offsets {removed.pos} span "
                f"{end - start}",
            )
        if not removed.text.strip():
            yield f"{location}.text", "is blank; blank boxes are never removed"
        if removed.reason in _HEADER_ONLY_REASONS and removed.class_ != "page-header":
            yield (
                f"{location}.reason",
                f"{removed.reason!r} applies to page headers only",
            )
        label = page.printed_page
        if removed.reason == "printed-page-label" and (
            label is None or label.box_index != removed.box_index
        ):
            yield f"{location}.reason", "box is not the page's printed-label box"
    spans.sort()
    for (_, previous_end, previous), (start, _, location) in itertools.pairwise(spans):
        if start < previous_end:
            yield f"{location}.pos", f"overlaps {previous}"


def _status_problems(where: str, page: CleanedPageModel) -> Iterator[Problem]:
    location = f"{where}.status"
    has_text = bool(page.markdown.strip())
    reasons = {item.reason for item in page.removed_elements}
    status = page.status
    if status == "originally-empty":
        if page.markdown or page.removed_elements or page.preserved_elements:
            yield location, "originally-empty pages have no Markdown and no elements"
        if page.stats.replacement_characters:
            yield location, "originally-empty pages have no replacement characters"
        return
    if status == "content":
        if not has_text:
            yield location, "'content' but the cleaned Markdown is blank"
        return
    if has_text:
        yield location, f"{status!r} but the cleaned Markdown has text"
    if not page.removed_elements:
        yield location, f"{status!r} needs removed elements (else originally-empty)"
    clean_blank_notice = (
        "blank-page-notice" in reasons
        and "unreadable-text" not in reasons
        and page.stats.replacement_characters == 0
    )
    if status == "intentionally-blank" and not clean_blank_notice:
        yield (
            location,
            "'intentionally-blank' needs a removed blank-page notice and no "
            "unreadable or damaged content",
        )
    if status == "empty-after-cleaning" and clean_blank_notice:
        yield location, "should be 'intentionally-blank'"


def _cleaned_stats_problems(model: CleanedFileV22) -> Iterator[Problem]:
    stats = model.stats
    pages = model.pages
    original = sum(page.stats.original_chars for page in pages)
    cleaned = sum(page.stats.cleaned_chars for page in pages)
    layout = sum(page.stats.layout_chars_removed for page in pages)
    replacement = sum(page.stats.replacement_characters for page in pages)
    expected: dict[str, object] = {
        "original_chars": original,
        "cleaned_chars": cleaned,
        "chars_removed": original - cleaned,
        "reduction_percent": reduction_percent(original, original - cleaned),
        "layout_chars_removed": layout,
        "normalization_chars_removed": original - cleaned - layout,
        "replacement_characters": replacement,
        "removed_elements_by_reason": {
            reason: sum(
                item.reason == reason
                for page in pages
                for item in page.removed_elements
            )
            for reason in REMOVAL_REASONS
        },
        "preserved_elements_by_reason": {
            reason: sum(
                item.reason == reason
                for page in pages
                for item in page.preserved_elements
            )
            for reason in PRESERVATION_REASONS
        },
        "pages_by_status": {
            status: [page.page_number for page in pages if page.status == status]
            for status in PAGE_STATUSES
        },
        "pages_with_replacement_characters": [
            page.page_number for page in pages if page.stats.replacement_characters
        ],
    }
    for field, value in expected.items():
        if getattr(stats, field) != value:
            yield f"stats.{field}", f"does not match the pages (expected {value!r})"


# ---------------------------------------------------------------------------
# Locations
# ---------------------------------------------------------------------------


def _page_location(index: int) -> str:
    return f"pages[{index}] (physical page {index + 1})"


def _location(loc: Sequence[str | int], *, tagged: bool = False) -> str:
    """Location -> ``pages[199] (physical page 200).markdown``.

    ``tagged``: a Pydantic location, which starts with the discriminator tag.
    """
    parts = list(loc)
    if tagged and parts and parts[0] in SUPPORTED_SCHEMA_VERSIONS:
        parts = parts[1:]  # drop the discriminator tag
    text = ""
    for position, part in enumerate(parts):
        if isinstance(part, int):
            if position > 0 and parts[position - 1] == "pages":
                text = text[: -len("pages")] + _page_location(part)
            else:
                text += f"[{part}]"
        else:
            text += f".{part}" if text else str(part)
    return text


# ---------------------------------------------------------------------------
# Schema 2.3: segmented checkpoint (AFT-007)
# ---------------------------------------------------------------------------
# A segmented checkpoint splits the cleaned (2.2) page Markdown into
# hierarchical sections. Every character of every cleaned page is owned by
# exactly one section span; the only text not copied from the source is the
# page separator joining a section's slices from consecutive pages. Like 2.2,
# it is not part of the 2.0/2.1 union, so older loaders keep rejecting it.

SEGMENTED_SCHEMA_VERSION = "2.3"
SEGMENTATION_RULES_VERSION = "1"
SEGMENTER_NAME = "backend.ingestion.segmentation"
PAGE_SEPARATOR = "\n\n"
"""Synthetic text joining one section's slices from consecutive pages."""
MAX_SEGMENTATION_WARNINGS = 1000
"""Warnings stored in a file; ``stats.warnings_by_code`` counts all of them."""
SECTION_SLUG_MAX_CHARS = 48
MAX_SEGMENTED_PROBLEMS = 1000
"""Consistency problems collected before validation stops looking (bounded)."""

RegionKind = Literal["front-matter", "chapter", "back-matter", "unassigned"]
SectionKind = Literal["heading", "preamble"]
SegmentationWarningCode = Literal[
    "missing-region-metadata",
    "unclosed-protected-block",
    "protected-block-crosses-page",
    "preamble-content",
    "heading-in-container",
    "possible-setext-heading",
    "empty-heading",
    "skipped-level",
    "level-inversion",
    "repeated-title",
    "damaged-text",
]
SEGMENTATION_WARNING_CODES: tuple[str, ...] = SegmentationWarningCode.__args__

_REGION_KEY_PATTERN = r"[a-z0-9]+(?:-[a-z0-9]+)*"
_SLUG_PATTERN = r"[a-z0-9]+(?:-[a-z0-9]+)*(?:~[1-9][0-9]*)?"
_RegionKey = Annotated[
    str, Field(pattern=rf"^{_REGION_KEY_PATTERN}$", min_length=1, max_length=64)
]
# A region key, then one slug per heading-path entry (at most 6 levels).
_SectionId = Annotated[
    str,
    Field(
        pattern=rf"^{_REGION_KEY_PATTERN}(?:/{_SLUG_PATTERN}){{1,6}}$", max_length=512
    ),
]
_HeadingLevel = Annotated[int, Field(ge=1, le=6)]


class SegmentationSourceModel(_Strict):
    filename: FileName
    """File name (not path) of the cleaned (2.2) checkpoint that was segmented."""
    sha256: _Sha256
    """SHA-256 of that file's bytes. Validation checks only its format; use
    ``segmentation.verify_segmented_against_source`` to check it against a file."""
    schema_version: Literal["2.2"]


class SegmenterModel(_Strict):
    name: Literal["backend.ingestion.segmentation"]
    rules_version: Literal["1"]
    page_separator: Literal["\n\n"]


class SegmentedPageModel(_Strict):
    page_number: PositiveInt
    printed_page: PrintedPageModel | None
    chapter: ChapterModel | None
    status: PageStatus
    region: _RegionKey | None
    """Region key; ``null`` for a page without content (it owns no span)."""
    chars: NonNegativeInt
    """Length of the cleaned page Markdown, in Unicode code points."""


class HeadingModel(_Strict):
    level: _HeadingLevel
    text: str
    """Inline Markdown of the heading, exactly as written."""
    title: str
    """``text`` without one outer emphasis pair (derived)."""


class SourceSpanModel(_Strict):
    page_number: PositiveInt
    start: NonNegativeInt
    """Inclusive offset in the cleaned page Markdown (Unicode code points)."""
    end: NonNegativeInt
    """Exclusive offset in the cleaned page Markdown."""
    offset: NonNegativeInt
    """Where this slice starts in the section's ``markdown``."""


class SectionModel(_Strict):
    section_id: _SectionId
    ordinal: NonNegativeInt
    parent_section_id: _SectionId | None
    depth: NonNegativeInt
    kind: SectionKind
    heading: HeadingModel | None
    heading_path: list[str] = Field(max_length=6)
    region: _RegionKey
    region_kind: RegionKind
    chapter: ChapterModel | None
    markdown: str
    markdown_sha256: _Sha256
    source_spans: list[SourceSpanModel] = Field(min_length=1)
    start_page: PositiveInt
    end_page: PositiveInt
    source_pages: list[PositiveInt]
    heading_only: bool
    replacement_characters: NonNegativeInt


class SegmentationWarningModel(_Strict):
    code: SegmentationWarningCode
    page_number: PositiveInt | None
    section_id: _SectionId | None
    message: Annotated[str, Field(max_length=MAX_MESSAGE_CHARS)]


class LevelInversionModel(_Strict):
    section_id: _SectionId
    page_number: PositiveInt
    level: _HeadingLevel
    parent_level: Annotated[int, Field(ge=0, le=5)]
    """Level of the section's parent heading; 0 for a root section."""
    next_section_id: _SectionId
    next_level: _HeadingLevel
    chapter_label: bool
    """The heading text is exactly ``Chapter N`` and N is the page's metadata
    chapter number."""


class RegionModel(_Strict):
    key: _RegionKey
    kind: RegionKind
    start_page: PositiveInt
    end_page: PositiveInt
    sections: PositiveInt


class SegmentationStatsModel(_Strict):
    sections: NonNegativeInt
    heading_sections: NonNegativeInt
    preamble_sections: NonNegativeInt
    sections_by_level: dict[Literal["1", "2", "3", "4", "5", "6"], NonNegativeInt]
    sections_by_region: dict[_RegionKey, PositiveInt]
    heading_only_sections: NonNegativeInt
    multi_page_sections: NonNegativeInt
    max_depth: NonNegativeInt
    max_section_chars: NonNegativeInt
    owned_chars: NonNegativeInt
    separator_chars: NonNegativeInt
    replacement_characters: NonNegativeInt
    sections_with_replacement_characters: NonNegativeInt
    pages_without_headings: list[PositiveInt]
    continuation_pages: list[PositiveInt]
    pages_without_content: list[PositiveInt]
    repeated_titles: NonNegativeInt
    skipped_levels: NonNegativeInt
    level_inversions: list[LevelInversionModel]
    regions: list[RegionModel]
    warnings_by_code: dict[SegmentationWarningCode, NonNegativeInt]


class SegmentedFileV23(_Strict):
    schema_version: Literal["2.3"]
    source: SegmentationSourceModel
    segmenter: SegmenterModel
    total_pages: PositiveInt
    document: DocumentModel
    pages: list[SegmentedPageModel]
    sections: list[SectionModel]
    warnings: list[SegmentationWarningModel] = Field(
        max_length=MAX_SEGMENTATION_WARNINGS
    )
    stats: SegmentationStatsModel


# -- Rules shared by the segmenter and the validator ------------------------
# The functions below take any objects with the named attributes, so the
# segmenter (dataclasses) and the validator (Pydantic models) apply exactly
# the same rules.


@dataclass(frozen=True, slots=True)
class RegionEvidence:
    """Authoritative metadata deciding a page's region."""

    page_number: int
    has_content: bool
    chapter_number: int | None
    label_kind: str | None
    label_prefix: str | None


def page_regions(
    evidence: Sequence[RegionEvidence],
) -> list[tuple[str, RegionKind] | None]:
    """Region ``(key, kind)`` of every page, or ``None`` for a page without content.

    In order: chapter metadata -> ``chapter-<n>``; before the first chapter
    page -> ``front-matter``; after the last chapter page (or in a document
    without chapters) a ``named`` or ``appendix`` printed label -> the slug of
    its prefix (``glossary``, ``appendix-a``); anything else with content ->
    ``unassigned-p<first page>``, shared by consecutive such pages and never
    merged into a neighboring region.
    """
    chapter_pages = [
        item.page_number for item in evidence if item.chapter_number is not None
    ]
    first = chapter_pages[0] if chapter_pages else None
    last = chapter_pages[-1] if chapter_pages else None
    regions: list[tuple[str, RegionKind] | None] = []
    previous: tuple[str, RegionKind] | None = None
    for item in evidence:
        if not item.has_content:
            regions.append(None)
            continue
        region: tuple[str, RegionKind]
        if item.chapter_number is not None:
            region = (f"chapter-{item.chapter_number}", "chapter")
        elif first is not None and item.page_number < first:
            region = ("front-matter", "front-matter")
        elif (last is None or item.page_number > last) and item.label_kind in (
            "named",
            "appendix",
        ):
            slug = slugify_identifier(item.label_prefix or "")
            if item.label_kind == "appendix":
                slug = f"appendix-{slug}" if slug else "appendix"
            region = (slug or "back-matter", "back-matter")
        elif previous is not None and previous[1] == "unassigned":
            region = previous
        else:
            region = (f"unassigned-p{item.page_number}", "unassigned")
        regions.append(region)
        previous = region
    return regions


def section_slug(title: str | None) -> str:
    """Identifier component for a section title (``None``: the preamble)."""
    if title is None:
        return "preamble"
    slug = slugify_identifier(title)
    if len(slug) > SECTION_SLUG_MAX_CHARS:
        cut = slug.rfind("-", 0, SECTION_SLUG_MAX_CHARS + 1)
        slug = slug[: cut if cut > 0 else SECTION_SLUG_MAX_CHARS].strip("-")
    return slug or "untitled"


@dataclass(frozen=True, slots=True)
class HierarchyNode:
    section_id: str
    parent_index: int | None
    parent_section_id: str | None
    depth: int
    heading_path: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Hierarchy:
    nodes: tuple[HierarchyNode, ...]
    skipped_levels: tuple[tuple[int, int, int], ...]
    """``(section index, parent level, level)`` where levels were skipped."""
    inversions: tuple[dict[str, object], ...]
    """Wire-form ``LevelInversionModel`` records, in document order."""


def replay_hierarchy(sections: Sequence[Any]) -> Hierarchy:
    """Parents, identifiers, depths and paths by the region-scoped stack rule.

    For each heading, the parent is the **nearest preceding heading in the
    same region run with a lower level** (pop the stack while the top's level
    is >= the new level). The stack is reset whenever the region changes. A
    preamble (no heading) has no parent and is never a parent.

    Identifiers: ``<parent id or region>/<slug>``, with ``~n`` for the n-th
    sibling (n >= 2) sharing the parent and slug. Parent identifiers are
    unique, so child identifiers are too.

    Iterative; O(number of sections); stack depth at most 6.
    """
    nodes: list[HierarchyNode] = []
    counters: dict[tuple[str, str], int] = {}
    skipped: list[tuple[int, int, int]] = []
    inversions: list[dict[str, object]] = []
    stack: list[tuple[int, int]] = []  # (level, section index)
    region: object = object()
    previous_heading: int | None = None
    for index, section in enumerate(sections):
        heading = section.heading
        if section.region != region:
            region = section.region
            stack.clear()
            previous_heading = None
        parent: int | None = None
        if heading is not None:
            level = heading.level
            while stack and stack[-1][0] >= level:
                stack.pop()
            parent = stack[-1][1] if stack else None
            if parent is not None:
                parent_level = sections[parent].heading.level
                if level > parent_level + 1:
                    skipped.append((index, parent_level, level))
        prefix = nodes[parent].section_id if parent is not None else str(region)
        slug = section_slug(heading.title if heading is not None else None)
        occurrence = counters.get((prefix, slug), 0) + 1
        counters[(prefix, slug)] = occurrence
        suffix = f"~{occurrence}" if occurrence > 1 else ""
        node = HierarchyNode(
            section_id=f"{prefix}/{slug}{suffix}",
            parent_index=parent,
            parent_section_id=nodes[parent].section_id if parent is not None else None,
            depth=nodes[parent].depth + 1 if parent is not None else 0,
            heading_path=(nodes[parent].heading_path if parent is not None else ())
            + ((heading.title,) if heading is not None else ()),
        )
        nodes.append(node)
        if heading is None:
            continue
        if previous_heading is not None:
            inversion = _inversion(sections, nodes, previous_heading, index)
            if inversion is not None:
                inversions.append(inversion)
        previous_heading = index
        stack.append((heading.level, index))
    return Hierarchy(tuple(nodes), tuple(skipped), tuple(inversions))


def _inversion(
    sections: Sequence[Any], nodes: Sequence[HierarchyNode], index: int, after: int
) -> dict[str, object] | None:
    """A heading followed by one whose level lies strictly between its parent's
    level and its own (the next heading "pops" it without reaching its parent)."""
    section = sections[index]
    heading = section.heading
    parent = nodes[index].parent_index
    parent_level = sections[parent].heading.level if parent is not None else 0
    next_level = sections[after].heading.level
    if not parent_level < next_level < heading.level:
        return None
    chapter = section.chapter
    return {
        "section_id": nodes[index].section_id,
        "page_number": section.start_page,
        "level": heading.level,
        "parent_level": parent_level,
        "next_section_id": nodes[after].section_id,
        "next_level": next_level,
        "chapter_label": chapter is not None
        and heading.title == f"Chapter {chapter.number}",
    }


def segmentation_stats(
    pages: Sequence[Any],
    sections: Sequence[Any],
    hierarchy: Hierarchy,
    warnings_by_code: Mapping[str, int],
) -> dict[str, Any]:
    """Statistics (wire form) derived from pages, sections and the hierarchy."""
    by_level = dict.fromkeys(("1", "2", "3", "4", "5", "6"), 0)
    by_region: dict[str, int] = {}
    regions: list[dict[str, Any]] = []
    titles: dict[str, int] = {}
    heading_pages: set[int] = set()
    first_span_owner: dict[int, int] = {}  # page -> start page of its offset-0 owner
    owned = separators = replacement = damaged = 0
    heading_only = multi_page = max_depth = max_chars = 0
    for section in sections:
        heading = section.heading
        spans = section.source_spans
        if heading is not None:
            by_level[str(heading.level)] += 1
            titles[heading.title] = titles.get(heading.title, 0) + 1
            heading_pages.add(section.start_page)
        by_region[section.region] = by_region.get(section.region, 0) + 1
        if regions and regions[-1]["key"] == section.region:
            regions[-1]["end_page"] = section.end_page
            regions[-1]["sections"] += 1
        else:
            regions.append(
                {
                    "key": section.region,
                    "kind": section.region_kind,
                    "start_page": section.start_page,
                    "end_page": section.end_page,
                    "sections": 1,
                }
            )
        for span in spans:
            owned += span.end - span.start
            if span.start == 0:
                first_span_owner[span.page_number] = section.start_page
        separators += (len(spans) - 1) * len(PAGE_SEPARATOR)
        replacement += section.replacement_characters
        damaged += section.replacement_characters > 0
        heading_only += section.heading_only
        multi_page += len(spans) > 1
        max_depth = max(max_depth, section.depth)
        max_chars = max(max_chars, len(section.markdown))
    content_pages = [page.page_number for page in pages if page.chars > 0]
    headed = sum(by_level.values())
    return {
        "sections": len(sections),
        "heading_sections": headed,
        "preamble_sections": len(sections) - headed,
        "sections_by_level": by_level,
        "sections_by_region": by_region,
        "heading_only_sections": heading_only,
        "multi_page_sections": multi_page,
        "max_depth": max_depth,
        "max_section_chars": max_chars,
        "owned_chars": owned,
        "separator_chars": separators,
        "replacement_characters": replacement,
        "sections_with_replacement_characters": damaged,
        "pages_without_headings": [n for n in content_pages if n not in heading_pages],
        "continuation_pages": [
            n for n in content_pages if first_span_owner.get(n, n) < n
        ],
        "pages_without_content": [page.page_number for page in pages if not page.chars],
        "repeated_titles": sum(1 for count in titles.values() if count > 1),
        "skipped_levels": len(hierarchy.skipped_levels),
        "level_inversions": list(hierarchy.inversions),
        "regions": regions,
        "warnings_by_code": {
            code: warnings_by_code.get(code, 0) for code in SEGMENTATION_WARNING_CODES
        },
    }


def is_heading_only(markdown: str) -> bool:
    """True if nothing but whitespace follows the section's first line."""
    match = LINE_ENDING.search(markdown)
    return match is None or not markdown[match.end() :].strip(" \t\r\n")


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


# -- Validation ---------------------------------------------------------------


def validate_segmented_checkpoint(
    data: object,
    *,
    error: type[SchemaValidationError] = SchemaValidationError,
) -> SegmentedFileV23:
    """Validate a parsed segmented checkpoint (schema 2.3): **structure only**.

    Strict structure, then self-consistency within the file: page numbering
    and metadata, regions recomputed from metadata, page tiling (every
    character of every page owned by exactly one span, in document order),
    span offsets and separators, ``markdown_sha256``, heading syntax,
    identifiers, the nearest-ancestor parent rule (stack replay), depths,
    heading paths, inversions and statistics.

    This proves the file is **consistent**, not that it is **correct**: an
    edit to section text, with its hash recomputed, passes. Only
    ``segmentation.verify_segmented_against_source`` (which needs the trusted
    2.2 file) detects that. ``segmentation.load_segmented_json`` additionally
    re-segments the file's own pages and requires an identical result.
    """
    if not isinstance(data, Mapping):
        raise error([("", f"expected a JSON object, got {type(data).__name__}")])
    data = dict(data)
    version = data.get("schema_version")
    if version != SEGMENTED_SCHEMA_VERSION:
        hint = (
            "; this is an earlier pipeline checkpoint, not a segmented one"
            if version in (*SUPPORTED_SCHEMA_VERSIONS, CLEANED_SCHEMA_VERSION)
            else ""
        )
        raise error(
            [
                (
                    "schema_version",
                    f"expected {SEGMENTED_SCHEMA_VERSION!r}, got {version!r}{hint}",
                )
            ]
        )
    problems = list(_surrogate_problems(data)) if _may_contain_surrogate(data) else []
    try:
        model = SegmentedFileV23.model_validate(data)
    except ValidationError as exc:
        problems += [
            (_location(item["loc"]), item["msg"])
            for item in exc.errors(include_url=False)[:MAX_SEGMENTED_PROBLEMS]
        ]
        raise error(problems, consistency_checked=False) from exc

    problems += itertools.islice(_segmented_problems(model), MAX_SEGMENTED_PROBLEMS)
    if problems:
        raise error(problems)
    return model


def _segmented_problems(model: SegmentedFileV23) -> Iterator[Problem]:
    sequence = list(itertools.islice(_page_sequence_problems(model), 100))
    yield from sequence
    yield from _document_problems(
        model.document, model.document.filename, model.total_pages
    )
    regions = page_regions(
        [
            RegionEvidence(
                page_number=page.page_number,
                has_content=page.chars > 0,
                chapter_number=page.chapter.number if page.chapter else None,
                label_kind=page.printed_page.kind if page.printed_page else None,
                label_prefix=page.printed_page.prefix if page.printed_page else None,
            )
            for page in model.pages
        ]
    )
    for index, page in enumerate(model.pages):
        yield from _segmented_page_problems(model, index, page, regions[index])
    tiling = list(_tiling_problems(model))
    yield from tiling
    if sequence or tiling:
        return  # spans cannot be mapped to pages reliably
    yield from _section_problems(model, regions)
    yield from _hierarchy_problems(model)
    yield from _warning_problems(model)


def _segmented_page_problems(
    model: SegmentedFileV23,
    index: int,
    page: SegmentedPageModel,
    region: tuple[str, RegionKind] | None,
) -> Iterator[Problem]:
    where = _page_location(index)
    if page.printed_page is not None:
        yield from _label_problems(f"{where}.printed_page", page.printed_page)
    yield from _chapter_problems(where, page, model.total_pages)
    if (page.chars > 0) != (page.status == "content"):
        yield (
            f"{where}.status",
            f"status {page.status!r} does not agree with {page.chars} chars",
        )
    expected = region[0] if region else None
    if page.region != expected:
        yield (
            f"{where}.region",
            f"{page.region!r}, but the page metadata gives {expected!r}",
        )


def _tiling_problems(model: SegmentedFileV23) -> Iterator[Problem]:
    """Spans, in section order, must cover every content page exactly once.

    Walks a cursor over the content pages: each span must start where the
    previous one ended (or at 0 on the next content page), and a section may
    continue onto another page only from the end of a page.
    """
    content = [(page.page_number, page.chars) for page in model.pages if page.chars]
    cursor = -1
    position = chars = 0
    for index, section in enumerate(model.sections):
        last = len(section.source_spans) - 1
        for position_in_section, span in enumerate(section.source_spans):
            where = f"sections[{index}].source_spans[{position_in_section}]"
            if cursor < 0 or position == chars:
                cursor += 1
                if cursor >= len(content):
                    yield where, "span after the end of the last content page"
                    return
                position = 0
                chars = content[cursor][1]
            page_number = content[cursor][0]
            if (span.page_number, span.start) != (page_number, position):
                yield (
                    where,
                    f"expected a span starting at page {page_number} offset "
                    f"{position}, got page {span.page_number} offset {span.start} "
                    "(gap, overlap, duplicate or wrong order)",
                )
                return
            if not span.start < span.end <= chars:
                yield (
                    where,
                    f"offsets [{span.start}, {span.end}) empty or beyond the "
                    f"page's {chars} chars",
                )
                return
            if position_in_section < last and span.end != chars:
                yield (
                    where,
                    "the section continues on another page but this span stops "
                    "before the end of its page",
                )
                return
            position = span.end
    if cursor < len(content) - 1 or (content and position != chars):
        missing = content[max(cursor, 0)][0] if content else None
        yield "sections", f"page {missing} content is not fully owned by any span"


def _section_problems(
    model: SegmentedFileV23, regions: Sequence[tuple[str, RegionKind] | None]
) -> Iterator[Problem]:
    pages = {page.page_number: (index, page) for index, page in enumerate(model.pages)}
    seen: set[str] = set()
    for index, section in enumerate(model.sections):
        where = f"sections[{index}]"
        if section.ordinal != index:
            yield f"{where}.ordinal", f"{section.ordinal} at position {index}"
        if section.section_id in seen:
            yield f"{where}.section_id", f"duplicate id {section.section_id!r}"
        seen.add(section.section_id)
        spans = section.source_spans
        page_numbers = [span.page_number for span in spans]
        if (section.start_page, section.end_page) != (
            page_numbers[0],
            page_numbers[-1],
        ):
            yield f"{where}.start_page", "start_page/end_page do not match the spans"
        if section.source_pages != page_numbers:
            yield f"{where}.source_pages", "does not match the spans"
        for number in page_numbers:
            page_index, page = pages[number]
            if regions[page_index] != (section.region, section.region_kind):
                yield (
                    f"{where}.region",
                    f"({section.region!r}, {section.region_kind!r}) differs from "
                    f"page {number}'s region",
                )
                break
        if section.chapter != pages[page_numbers[0]][1].chapter:
            yield f"{where}.chapter", f"differs from page {page_numbers[0]}'s chapter"
        yield from _section_text_problems(where, section)


def _section_text_problems(where: str, section: SectionModel) -> Iterator[Problem]:
    markdown = section.markdown
    expected_offset = 0
    for position, span in enumerate(section.source_spans):
        if position:
            separator = markdown[
                expected_offset : expected_offset + len(PAGE_SEPARATOR)
            ]
            if separator != PAGE_SEPARATOR:
                yield (
                    f"{where}.markdown",
                    f"{separator!r} instead of the page separator before span "
                    f"{position}",
                )
            expected_offset += len(PAGE_SEPARATOR)
        if span.offset != expected_offset:
            yield (
                f"{where}.source_spans[{position}].offset",
                f"{span.offset}, expected {expected_offset}",
            )
            return
        expected_offset += span.end - span.start
    if len(markdown) != expected_offset:
        yield (
            f"{where}.markdown",
            f"has {len(markdown)} chars, the spans and separators make "
            f"{expected_offset}",
        )
    if section.markdown_sha256 != text_sha256(markdown):
        yield f"{where}.markdown_sha256", "does not match the markdown"
    if section.replacement_characters != markdown.count(_REPLACEMENT_CHARACTER):
        yield f"{where}.replacement_characters", "does not match the markdown"
    if section.heading_only != (
        section.heading is not None and is_heading_only(markdown)
    ):
        yield f"{where}.heading_only", "does not match the markdown"
    first_line = LINE_ENDING.split(markdown, maxsplit=1)[0]
    if (section.kind == "heading") != (section.heading is not None):
        yield f"{where}.kind", f"{section.kind!r} does not agree with heading"
    elif section.heading is not None:
        parsed = parse_atx_heading(first_line)
        expected = (
            (parsed.level, parsed.text, parsed.title) if parsed is not None else None
        )
        actual = (section.heading.level, section.heading.text, section.heading.title)
        if expected != actual:
            yield (
                f"{where}.heading",
                "does not match the ATX heading on the section's first line",
            )


def _hierarchy_problems(model: SegmentedFileV23) -> Iterator[Problem]:
    sections = model.sections
    hierarchy = replay_hierarchy(sections)
    for index, (section, node) in enumerate(
        zip(sections, hierarchy.nodes, strict=True)
    ):
        where = f"sections[{index}]"
        if (
            section.kind == "preamble"
            and index
            and (sections[index - 1].region == section.region)
        ):
            yield where, "a preamble must be the first section of its region"
        if section.parent_section_id != node.parent_section_id:
            yield (
                f"{where}.parent_section_id",
                f"{section.parent_section_id!r}, but the nearest preceding "
                f"lower-level heading in the region is {node.parent_section_id!r}",
            )
        if section.section_id != node.section_id:
            yield f"{where}.section_id", f"expected {node.section_id!r}"
        if section.depth != node.depth:
            yield f"{where}.depth", f"{section.depth}, expected {node.depth}"
        if tuple(section.heading_path) != node.heading_path:
            yield f"{where}.heading_path", "does not follow the parent chain"
    stats = model.stats.model_dump(mode="python")
    expected = segmentation_stats(
        model.pages, sections, hierarchy, model.stats.warnings_by_code
    )
    for field, value in expected.items():
        if stats[field] != value:
            yield f"stats.{field}", "does not match the pages and sections"


def _warning_problems(model: SegmentedFileV23) -> Iterator[Problem]:
    ids = {section.section_id for section in model.sections}
    listed: dict[str, int] = {}
    totals: Mapping[str, int] = model.stats.warnings_by_code
    for index, warning in enumerate(model.warnings):
        where = f"warnings[{index}]"
        listed[warning.code] = listed.get(warning.code, 0) + 1
        if warning.section_id is not None and warning.section_id not in ids:
            yield f"{where}.section_id", f"no section {warning.section_id!r}"
        if warning.page_number is not None and warning.page_number > model.total_pages:
            yield f"{where}.page_number", "beyond total_pages"
    total = sum(totals.values())
    if len(model.warnings) != min(total, MAX_SEGMENTATION_WARNINGS):
        yield (
            "warnings",
            f"{len(model.warnings)} listed, but stats.warnings_by_code totals "
            f"{total} (at most {MAX_SEGMENTATION_WARNINGS} are listed)",
        )
    for code, count in listed.items():
        if count > totals.get(code, 0):
            yield "stats.warnings_by_code", f"{code!r} lists more warnings than counted"


# ---------------------------------------------------------------------------
# Schema 2.4: chunked checkpoint (AFT-008)
# ---------------------------------------------------------------------------
# A chunked checkpoint splits each section of a segmented (2.3) checkpoint
# into chunks with one configured strategy. A chunk's text is an exact slice
# of its section's Markdown (section-relative code-point offsets); chunks never
# cross sections. Sections without content (whitespace only) get no chunks.

CHUNKED_SCHEMA_VERSION = "2.4"
CHUNKER_NAME = "backend.ingestion.chunking"
MAX_CHUNKS = 200_000
"""Chunks per document; enforced while ranges are produced."""
MAX_GENERATED_CHARS = 64_000_000
"""Total chunk text (code points, overlap included); enforced before slicing."""
MAX_CHUNK_SOURCE_SPANS = 1_000_000
"""Total page spans over all chunks (repeated metadata); enforced while built."""
MAX_CHUNKED_OUTPUT_BYTES = 256 * 1024 * 1024
"""Serialized file size; equal to the input read limit, so any file the
chunker writes can be read back. Checked before anything is written."""
MAX_CHUNKING_WARNINGS = 1000
"""Warnings stored in a file; ``stats.warnings_by_code`` counts all of them."""
MAX_SKIPPED_SECTION_IDS = 1000
MAX_CHUNKED_PROBLEMS = 1000

ChunkingWarningCode = Literal[
    "combining-mark-split",
    "mid-word-split",
    "mid-line-split",
    "table-split",
    "list-split",
    "safety-text-split",
]
CHUNKING_WARNING_CODES: tuple[str, ...] = ChunkingWarningCode.__args__

_ConfigId = Annotated[str, Field(pattern=rf"^[0-9a-f]{{{CONFIG_ID_HEX_CHARS}}}$")]


class ChunkingSourceModel(_Strict):
    filename: FileName
    """File name (not path) of the segmented (2.3) checkpoint that was chunked."""
    sha256: _Sha256
    """SHA-256 of that file's bytes. Validation checks only its format; use
    ``chunking.verify_chunked_against_source`` to check it against a file."""
    schema_version: Literal["2.3"]


class ChunkingConfigModel(_Strict):
    # Plain types here: the rules (ranges, combinations) are checked by
    # ``chunking_strategies.config_problems``, the same function the chunker uses.
    strategy: str
    unit: str
    chunk_size: int
    overlap: int
    separators: list[str] = Field(max_length=MAX_SEPARATORS)


class ChunkerModel(_Strict):
    name: Literal["backend.ingestion.chunking"]
    rules_version: Literal["1"]
    config_id: _ConfigId
    config: ChunkingConfigModel


class ChunkedPageModel(_Strict):
    page_number: PositiveInt
    printed_page: PrintedPageModel | None
    chapter: ChapterModel | None
    region: _RegionKey | None


class ChunkedSectionModel(_Strict):
    """Section structure and provenance, copied from 2.3 (without its text)."""

    section_id: _SectionId
    ordinal: NonNegativeInt
    parent_section_id: _SectionId | None
    depth: NonNegativeInt
    kind: SectionKind
    heading_path: list[str] = Field(max_length=6)
    region: _RegionKey
    region_kind: RegionKind
    chapter: ChapterModel | None
    chars: NonNegativeInt
    """Length of the section Markdown (page separators included)."""
    markdown_sha256: _Sha256
    source_spans: list[SourceSpanModel] = Field(min_length=1)
    source_pages: list[PositiveInt]
    """The parent section's pages (``chunks[].pages`` are a chunk's own)."""
    heading_only: bool
    replacement_characters: NonNegativeInt
    chunk_count: NonNegativeInt
    """0 for a skipped (whitespace-only) section."""


class ChunkSpanModel(_Strict):
    page_number: PositiveInt
    start: NonNegativeInt
    """Inclusive offset in the cleaned page Markdown (Unicode code points)."""
    end: NonNegativeInt
    """Exclusive offset in the cleaned page Markdown."""


class ChunkModel(_Strict):
    chunk_id: Annotated[str, Field(min_length=1, max_length=640)]
    ordinal: NonNegativeInt
    section_id: _SectionId
    index: NonNegativeInt
    """Position within the section (0-based)."""
    start: NonNegativeInt
    """Inclusive offset in the section Markdown (Unicode code points)."""
    end: PositiveInt
    """Exclusive offset in the section Markdown."""
    overlap_before: NonNegativeInt
    """Characters shared with the previous chunk of the same section."""
    text: str
    text_sha256: _Sha256
    pages: list[PositiveInt]
    """The pages this chunk's own characters come from; empty if the chunk
    holds only synthetic page-separator characters."""
    source_spans: list[ChunkSpanModel]
    whitespace_only: bool
    replacement_characters: NonNegativeInt


class ChunkingWarningModel(_Strict):
    code: ChunkingWarningCode
    chunk_id: Annotated[str, Field(min_length=1, max_length=640)]
    """The chunk that ends at the split."""
    offset: PositiveInt
    """Section-relative position of the split (the chunk's ``end``)."""
    message: Annotated[str, Field(max_length=MAX_MESSAGE_CHARS)]


class ChunkSizeStatsModel(_Strict):
    min: NonNegativeInt
    max: NonNegativeInt
    mean: float
    median: float


class ChunkingStatsModel(_Strict):
    input_sections: NonNegativeInt
    chunked_sections: NonNegativeInt
    skipped_sections: NonNegativeInt
    skipped_section_ids: list[_SectionId] = Field(max_length=MAX_SKIPPED_SECTION_IDS)
    section_chars: NonNegativeInt
    separator_chars: NonNegativeInt
    source_chars: NonNegativeInt
    skipped_chars: NonNegativeInt
    chunked_chars: NonNegativeInt
    chunks: NonNegativeInt
    generated_chars: NonNegativeInt
    generated_source_chars: NonNegativeInt
    generated_separator_chars: NonNegativeInt
    overlap_chars: NonNegativeInt
    amplification: float | None
    chunk_chars: ChunkSizeStatsModel | None
    oversized_sections: NonNegativeInt
    max_chunks_per_section: NonNegativeInt
    heading_only_chunks: NonNegativeInt
    whitespace_only_chunks: NonNegativeInt
    separator_only_chunks: NonNegativeInt
    multi_page_chunks: NonNegativeInt
    replacement_characters: NonNegativeInt
    warnings_by_code: dict[ChunkingWarningCode, NonNegativeInt]


class ChunkedFileV24(_Strict):
    schema_version: Literal["2.4"]
    source: ChunkingSourceModel
    chunker: ChunkerModel
    total_pages: PositiveInt
    document: DocumentModel
    pages: list[ChunkedPageModel]
    sections: list[ChunkedSectionModel]
    chunks: list[ChunkModel] = Field(max_length=MAX_CHUNKS)
    warnings: list[ChunkingWarningModel] = Field(max_length=MAX_CHUNKING_WARNINGS)
    stats: ChunkingStatsModel


# -- Rules shared by the chunker and the validator ----------------------------


def chunk_source_spans(
    spans: Sequence[Any], offsets: Sequence[int], start: int, end: int
) -> list[tuple[int, int, int]]:
    """Page spans ``(page_number, start, end)`` of section range ``[start, end)``.

    ``spans`` are the section's source spans (``page_number``, ``start``,
    ``end``, ``offset``) and ``offsets`` their ``offset`` values (sorted).
    Each section span covers ``[offset, offset + end - start)`` of the section
    Markdown; the page separators between them belong to no page, so a range
    inside a separator has no spans. Offsets are code points.
    """
    result: list[tuple[int, int, int]] = []
    index = max(bisect.bisect_right(offsets, start) - 1, 0)
    while index < len(spans) and spans[index].offset < end:
        span = spans[index]
        low = max(start, span.offset)
        high = min(end, span.offset + span.end - span.start)
        if low < high:
            shift = span.start - span.offset
            result.append((span.page_number, low + shift, high + shift))
        index += 1
    return result


def ordered_pages(spans: Sequence[tuple[int, int, int]]) -> list[int]:
    """Distinct page numbers of ``spans``, in order."""
    pages: list[int] = []
    for page_number, _, _ in spans:
        if not pages or pages[-1] != page_number:
            pages.append(page_number)
    return pages


def chunk_id(config_id_: str, section_id: str, start: int, end: int) -> str:
    return f"{config_id_}:{section_id}@{start}-{end}"


# -- Validation ---------------------------------------------------------------


def validate_chunked_checkpoint(
    data: object,
    *,
    error: type[SchemaValidationError] = SchemaValidationError,
) -> ChunkedFileV24:
    """Validate a parsed chunked checkpoint (schema 2.4): **structure only**.

    Strict structure, then self-consistency within the file: page numbering,
    the configuration and its ``config_id``, section span arithmetic, chunk
    order and coverage (exact ranges for ``fixed`` and ``sliding``; a tiling
    for ``recursive``), overlaps that agree, chunk identifiers, hashes, page
    spans recomputed from the section spans, each section rebuilt from its
    chunks against ``markdown_sha256``, and warning references.

    This proves the file is **consistent**, not that it is **correct**: a
    content edit with every dependent hash recomputed passes, and the text
    of skipped (whitespace-only) sections is not stored at all.
    ``chunking.load_chunked_json`` additionally re-chunks the rebuilt
    sections (which also checks statistics and warnings), and only
    ``chunking.verify_chunked_against_source`` (which needs the trusted 2.3
    file) proves the content matches its source.
    """
    if not isinstance(data, Mapping):
        raise error([("", f"expected a JSON object, got {type(data).__name__}")])
    data = dict(data)
    version = data.get("schema_version")
    if version != CHUNKED_SCHEMA_VERSION:
        earlier = (*SUPPORTED_SCHEMA_VERSIONS, CLEANED_SCHEMA_VERSION)
        hint = (
            "; this is an earlier pipeline checkpoint, not a chunked one"
            if version in (*earlier, SEGMENTED_SCHEMA_VERSION)
            else ""
        )
        raise error(
            [
                (
                    "schema_version",
                    f"expected {CHUNKED_SCHEMA_VERSION!r}, got {version!r}{hint}",
                )
            ]
        )
    problems = list(_surrogate_problems(data)) if _may_contain_surrogate(data) else []
    try:
        model = ChunkedFileV24.model_validate(data)
    except ValidationError as exc:
        problems += [
            (_location(item["loc"]), item["msg"])
            for item in exc.errors(include_url=False)[:MAX_CHUNKED_PROBLEMS]
        ]
        raise error(problems, consistency_checked=False) from exc

    problems += itertools.islice(_chunked_problems(model), MAX_CHUNKED_PROBLEMS)
    if problems:
        raise error(problems)
    return model


def _chunked_problems(model: ChunkedFileV24) -> Iterator[Problem]:
    yield from itertools.islice(_page_sequence_problems(model), 100)
    yield from _document_problems(
        model.document, model.document.filename, model.total_pages
    )
    config = model.chunker.config
    config_errors = config_problems(
        config.strategy,
        config.unit,
        config.chunk_size,
        config.overlap,
        config.separators,
    )
    for message in config_errors:
        yield "chunker.config", message
    if config_errors:
        return  # coverage cannot be checked without a valid configuration
    if model.chunker.config_id != config_id(config.model_dump(mode="python")):
        yield "chunker.config_id", "does not match the configuration"
    structure = list(_chunked_section_problems(model))
    yield from structure
    if structure:
        return  # chunks cannot be matched to sections reliably
    yield from _chunk_problems(model)
    yield from _chunking_warning_problems(model)


def _chunked_section_problems(model: ChunkedFileV24) -> Iterator[Problem]:
    seen: set[str] = set()
    for index, section in enumerate(model.sections):
        where = f"sections[{index}]"
        if section.ordinal != index:
            yield f"{where}.ordinal", f"expected {index}, got {section.ordinal}"
        if section.section_id in seen:
            yield f"{where}.section_id", "duplicate section_id"
        if section.parent_section_id is not None and (
            section.parent_section_id not in seen
        ):
            yield f"{where}.parent_section_id", "not an earlier section"
        seen.add(section.section_id)
        position = 0
        previous_page = 0
        for number, span in enumerate(section.source_spans):
            if span.offset != position:
                yield f"{where}.source_spans[{number}].offset", f"expected {position}"
            if span.end <= span.start:
                yield f"{where}.source_spans[{number}]", "empty or reversed span"
            if not previous_page < span.page_number <= model.total_pages:
                yield f"{where}.source_spans[{number}].page_number", "out of order"
            previous_page = span.page_number
            position = span.offset + span.end - span.start + len(PAGE_SEPARATOR)
        if section.chars != position - len(PAGE_SEPARATOR):
            yield f"{where}.chars", "does not match the source spans"
        if section.source_pages != [span.page_number for span in section.source_spans]:
            yield f"{where}.source_pages", "does not match the source spans"
    counted = sum(section.chunk_count for section in model.sections)
    if counted != len(model.chunks):
        yield "chunks", f"{len(model.chunks)} chunks, but sections count {counted}"


def _chunk_problems(model: ChunkedFileV24) -> Iterator[Problem]:
    position = 0
    for section in model.sections:
        chunks = model.chunks[position : position + section.chunk_count]
        yield from _section_chunk_problems(model, position, section, chunks)
        position += section.chunk_count


def _section_chunk_problems(
    model: ChunkedFileV24,
    first: int,
    section: ChunkedSectionModel,
    chunks: Sequence[ChunkModel],
) -> Iterator[Problem]:
    config = model.chunker.config
    where_section = f"sections[{section.ordinal}]"
    if not chunks:
        # Only whitespace-only sections are skipped, and those are always
        # preambles (a heading section has its heading line).
        if section.kind != "preamble":
            yield f"{where_section}.chunk_count", "a heading section must have chunks"
        if section.heading_only:
            yield f"{where_section}.heading_only", "a skipped section is not a heading"
        if section.replacement_characters:
            yield (
                f"{where_section}.replacement_characters",
                "a skipped section has no replacement characters",
            )
        return
    ranges = [(chunk.start, chunk.end) for chunk in chunks]
    if config.strategy == "recursive":
        expected_starts = [0] + [end for _, end in ranges[:-1]]
        if [start for start, _ in ranges] != expected_starts or (
            ranges[-1][1] != section.chars
        ):
            yield where_section, "recursive chunks do not tile the section"
            return
    else:
        expected = itertools.islice(
            fixed_ranges(section.chars, config.chunk_size)
            if config.strategy == "fixed"
            else sliding_ranges(section.chars, config.chunk_size, config.overlap),
            len(ranges) + 1,
        )
        if list(expected) != ranges:
            yield where_section, f"chunk ranges do not follow {config.strategy}"
            return
    offsets = [span.offset for span in section.source_spans]
    pieces: list[str] = []
    previous: ChunkModel | None = None
    for number, chunk in enumerate(chunks):
        where = f"chunks[{first + number}]"
        if chunk.ordinal != first + number:
            yield f"{where}.ordinal", f"expected {first + number}"
        if chunk.section_id != section.section_id or chunk.index != number:
            yield where, "section_id or index does not match the section order"
        if not 0 < chunk.end - chunk.start <= config.chunk_size:
            yield where, "length is outside 1..chunk_size"
        if chunk.chunk_id != chunk_id(
            model.chunker.config_id, section.section_id, chunk.start, chunk.end
        ):
            yield f"{where}.chunk_id", "does not match config_id, section and range"
        if len(chunk.text) != chunk.end - chunk.start:
            yield f"{where}.text", "length does not match start and end"
            return
        if chunk.text_sha256 != text_sha256(chunk.text):
            yield f"{where}.text_sha256", "does not match the text"
        overlap = previous.end - chunk.start if previous is not None else 0
        if chunk.overlap_before != overlap:
            yield f"{where}.overlap_before", f"expected {overlap}"
        if previous is not None and (
            chunk.text[:overlap] != previous.text[len(previous.text) - overlap :]
        ):
            yield f"{where}.text", "overlap differs from the previous chunk"
        if chunk.whitespace_only != (not chunk.text.strip()):
            yield f"{where}.whitespace_only", "does not match the text"
        if chunk.replacement_characters != chunk.text.count(_REPLACEMENT_CHARACTER):
            yield f"{where}.replacement_characters", "does not match the text"
        spans = chunk_source_spans(
            section.source_spans, offsets, chunk.start, chunk.end
        )
        if [(s.page_number, s.start, s.end) for s in chunk.source_spans] != spans:
            yield f"{where}.source_spans", "do not match the section's source spans"
        if chunk.pages != ordered_pages(spans):
            yield f"{where}.pages", "do not match the chunk's source spans"
        pieces.append(chunk.text[overlap:])
        previous = chunk
    rebuilt = "".join(pieces)
    yield from _rebuilt_section_problems(where_section, section, rebuilt)


def _rebuilt_section_problems(
    where: str, section: ChunkedSectionModel, rebuilt: str
) -> Iterator[Problem]:
    if text_sha256(rebuilt) != section.markdown_sha256:
        yield f"{where}.markdown_sha256", "does not match the text rebuilt from chunks"
    for span in section.source_spans[1:]:
        separator = rebuilt[span.offset - len(PAGE_SEPARATOR) : span.offset]
        if separator != PAGE_SEPARATOR:
            yield f"{where}.source_spans", "page separator text is not PAGE_SEPARATOR"
            break
    if not rebuilt.strip():
        yield where, "a whitespace-only section must have no chunks"
    if section.heading_only != (section.kind == "heading" and is_heading_only(rebuilt)):
        yield f"{where}.heading_only", "does not match the rebuilt text"
    if section.replacement_characters != rebuilt.count(_REPLACEMENT_CHARACTER):
        yield f"{where}.replacement_characters", "does not match the rebuilt text"


def _chunking_warning_problems(model: ChunkedFileV24) -> Iterator[Problem]:
    ends = {chunk.chunk_id: chunk.end for chunk in model.chunks}
    for index, warning in enumerate(model.warnings):
        where = f"warnings[{index}]"
        if warning.chunk_id not in ends:
            yield f"{where}.chunk_id", "no such chunk"
        elif ends[warning.chunk_id] != warning.offset:
            yield f"{where}.offset", "is not the end of its chunk"
    total = sum(model.stats.warnings_by_code.values())
    if len(model.warnings) != min(total, MAX_CHUNKING_WARNINGS):
        yield (
            "warnings",
            f"{len(model.warnings)} listed, but stats.warnings_by_code totals "
            f"{total} (at most {MAX_CHUNKING_WARNINGS} are listed)",
        )


# ---------------------------------------------------------------------------
# Schema 2.5: contextual checkpoint (AFT-009)
# ---------------------------------------------------------------------------
# A contextual checkpoint copies every chunk of a chunked (2.4) checkpoint
# unchanged (identifier, offsets, text, hash, page spans) and adds the
# document, page, section and retrieval metadata each chunk needs downstream,
# plus a deterministic ``embedding_text`` (context lines, a blank line, then
# the original text). Section hierarchy is never rewritten: a corrected
# *contextual* heading path is stored next to the syntactic one.

CONTEXTUAL_SCHEMA_VERSION = "2.5"
CONTEXTUALIZER_NAME = "backend.ingestion.contextual"
CONTEXTUAL_RULES_VERSION = "1"
EMBEDDING_TEXT_TEMPLATE = "v1"
MAX_CONTEXTUAL_OUTPUT_BYTES = 256 * 1024 * 1024
"""Serialized file size; equal to the input read limit (see 2.4)."""
MAX_DRILL_GROUPS = 1000
MAX_CONTEXTUAL_PROBLEMS = 1000

ContentClass = Literal[
    "contents",
    "front-matter",
    "exercise",
    "chapter",
    "glossary",
    "references",
    "index",
    "back-matter",
    "unassigned",
]
CONTENT_CLASSES: tuple[str, ...] = ContentClass.__args__
DrillEvidence = Literal["drill-heading", "numbering-restart", "figure-caption-code"]


class ContextualSourceModel(_Strict):
    filename: FileName
    """File name (not path) of the chunked (2.4) checkpoint."""
    sha256: _Sha256
    """SHA-256 of that file's bytes; checked against a file only by
    ``contextual.verify_contextual_against_source``."""
    schema_version: Literal["2.4"]


class ContextualizerModel(_Strict):
    name: Literal["backend.ingestion.contextual"]
    rules_version: Literal["1"]
    embedding_text_template: Literal["v1"]


class DrillGroupModel(_Strict):
    section_id: _SectionId
    title: NonBlankStr
    code: NonBlankStr | None
    region: _RegionKey
    syntactic_parent_section_id: _SectionId | None
    contextual_parent_section_id: _SectionId | None
    first_exercise_section_id: _SectionId
    member_section_ids: list[_SectionId]
    unassigned_section_ids: list[_SectionId]
    """Sections inside the group's range with no evidence of membership."""
    ambiguous_section_ids: list[_SectionId]
    """Exercises in range whose root heading differs from the group's."""
    evidence: list[DrillEvidence] = Field(min_length=1)


class PageLabelModel(_Strict):
    page_number: PositiveInt
    label: TrimmedStr | None
    """The printed page label, or null when the page has none (never invented)."""


class ChapterRefModel(_Strict):
    number: PositiveInt
    title: NonBlankStr | None


class ContextualChunkModel(_Strict):
    # Copied unchanged from 2.4.
    chunk_id: Annotated[str, Field(min_length=1, max_length=640)]
    ordinal: NonNegativeInt
    section_id: _SectionId
    index: NonNegativeInt
    start: NonNegativeInt
    end: PositiveInt
    text: str
    text_sha256: _Sha256
    pages: list[PositiveInt]
    source_spans: list[ChunkSpanModel]
    # Document identity (the rest is in the top-level ``document``).
    document_id: str
    edition_id: str
    # Page and section metadata.
    page_labels: list[PageLabelModel]
    heading_path: list[str] = Field(max_length=6)
    contextual_heading_path: list[str] = Field(max_length=7)
    parent_section_id: _SectionId | None
    depth: NonNegativeInt
    kind: SectionKind
    drill_group_id: _SectionId | None
    chapter: ChapterRefModel | None
    region: _RegionKey
    region_kind: RegionKind
    chars: NonNegativeInt
    # Retrieval metadata (labels only: nothing is excluded here).
    content_class: ContentClass
    heading_only: bool
    whitespace_only: bool
    damaged: bool
    # Contextual embedding text.
    embedding_text: str
    embedding_text_sha256: _Sha256
    context_chars: NonNegativeInt


class ContextCharsModel(_Strict):
    total: NonNegativeInt
    mean: float
    max: NonNegativeInt


class MissingMetadataModel(_Strict):
    chapter: NonNegativeInt
    """Chunks without a chapter."""
    printed_label: NonNegativeInt
    """Chunks with at least one page that has no printed label."""
    heading_path: NonNegativeInt
    """Chunks without any heading path (preambles)."""


class ContextualStatsModel(_Strict):
    chunks: NonNegativeInt
    text_chars: NonNegativeInt
    embedding_chars: NonNegativeInt
    context_chars: ContextCharsModel | None
    embedding_amplification: float | None
    content_class: dict[ContentClass, NonNegativeInt]
    drill_group_rules: Literal["applied", "not-applied"]
    drill_groups: NonNegativeInt
    drill_group_members: NonNegativeInt
    contextual_path_corrections: NonNegativeInt
    """Chunks whose contextual heading path differs from the syntactic one."""
    unassigned_in_group_range: NonNegativeInt
    ambiguous_members: NonNegativeInt
    missing: MissingMetadataModel


class ContextualFileV25(_Strict):
    schema_version: Literal["2.5"]
    source: ContextualSourceModel
    contextualizer: ContextualizerModel
    chunker: ChunkerModel
    document: DocumentModel
    drill_groups: list[DrillGroupModel] = Field(max_length=MAX_DRILL_GROUPS)
    chunks: list[ContextualChunkModel] = Field(max_length=MAX_CHUNKS)
    stats: ContextualStatsModel


def validate_contextual_checkpoint(
    data: object,
    *,
    error: type[SchemaValidationError] = SchemaValidationError,
) -> ContextualFileV25:
    """Validate a parsed contextual checkpoint (schema 2.5): **structure only**.

    Strict structure, then self-consistency within the file: the chunker
    configuration and ``config_id``, chunk identifiers, ordinals, hashes,
    lengths, pages against spans, page labels against pages, document
    identity on every chunk, ``embedding_text`` ending with the exact text,
    and drill-group references. ``contextual.load_contextual_json``
    additionally rebuilds every embedding text, content class and statistic
    from the file's own fields.

    This proves the file is **consistent**, not **correct**: only
    ``contextual.verify_contextual_against_source`` (which needs the trusted
    2.4 file) proves the metadata matches its source.
    """
    if not isinstance(data, Mapping):
        raise error([("", f"expected a JSON object, got {type(data).__name__}")])
    data = dict(data)
    version = data.get("schema_version")
    if version != CONTEXTUAL_SCHEMA_VERSION:
        earlier = (
            *SUPPORTED_SCHEMA_VERSIONS,
            CLEANED_SCHEMA_VERSION,
            SEGMENTED_SCHEMA_VERSION,
            CHUNKED_SCHEMA_VERSION,
        )
        hint = (
            "; this is an earlier pipeline checkpoint, not a contextual one"
            if version in earlier
            else ""
        )
        raise error(
            [
                (
                    "schema_version",
                    f"expected {CONTEXTUAL_SCHEMA_VERSION!r}, got {version!r}{hint}",
                )
            ]
        )
    problems = list(_surrogate_problems(data)) if _may_contain_surrogate(data) else []
    try:
        model = ContextualFileV25.model_validate(data)
    except ValidationError as exc:
        problems += [
            (_location(item["loc"]), item["msg"])
            for item in exc.errors(include_url=False)[:MAX_CONTEXTUAL_PROBLEMS]
        ]
        raise error(problems, consistency_checked=False) from exc
    problems += itertools.islice(_contextual_problems(model), MAX_CONTEXTUAL_PROBLEMS)
    if problems:
        raise error(problems)
    return model


def _contextual_problems(model: ContextualFileV25) -> Iterator[Problem]:
    document = model.document
    yield from _document_problems(document, document.filename, document.total_pages)
    config = model.chunker.config
    config_errors = config_problems(
        config.strategy, config.unit, config.chunk_size, config.overlap,
        config.separators,
    )  # fmt: skip
    for message in config_errors:
        yield "chunker.config", message
    if not config_errors and model.chunker.config_id != config_id(
        config.model_dump(mode="python")
    ):
        yield "chunker.config_id", "does not match the configuration"
    groups = {group.section_id: group for group in model.drill_groups}
    if len(groups) != len(model.drill_groups):
        yield "drill_groups", "duplicate section_id"
    seen: set[str] = set()
    for number, chunk in enumerate(model.chunks):
        where = f"chunks[{number}]"
        if chunk.ordinal != number:
            yield f"{where}.ordinal", f"expected {number}"
        if chunk.chunk_id in seen:
            yield f"{where}.chunk_id", "duplicate chunk_id"
        seen.add(chunk.chunk_id)
        if chunk.chunk_id != chunk_id(
            model.chunker.config_id, chunk.section_id, chunk.start, chunk.end
        ):
            yield f"{where}.chunk_id", "does not match config_id, section and range"
        if len(chunk.text) != chunk.end - chunk.start:
            yield f"{where}.text", "length does not match start and end"
        if chunk.text_sha256 != text_sha256(chunk.text):
            yield f"{where}.text_sha256", "does not match the text"
        spans = [(s.page_number, s.start, s.end) for s in chunk.source_spans]
        if chunk.pages != ordered_pages(spans):
            yield f"{where}.pages", "do not match the chunk's source spans"
        if [label.page_number for label in chunk.page_labels] != chunk.pages:
            yield f"{where}.page_labels", "do not match the chunk's pages"
        if (chunk.document_id, chunk.edition_id) != (
            document.document_id,
            document.edition_id,
        ):
            yield where, "document_id or edition_id differs from the document"
        if not chunk.embedding_text.endswith(chunk.text):
            yield f"{where}.embedding_text", "does not end with the chunk text"
        if chunk.context_chars != len(chunk.embedding_text) - len(chunk.text):
            yield f"{where}.context_chars", "does not match the embedding text"
        if chunk.embedding_text_sha256 != text_sha256(chunk.embedding_text):
            yield f"{where}.embedding_text_sha256", "does not match the embedding text"
        if chunk.drill_group_id is not None:
            group = groups.get(chunk.drill_group_id)
            if group is None:
                yield f"{where}.drill_group_id", "no such drill group"
            elif chunk.section_id != group.section_id and (
                chunk.section_id not in group.member_section_ids
            ):
                yield f"{where}.drill_group_id", "section is not a member of the group"
