"""Strict validation of ingestion checkpoints at the file boundary (AFT-005).

Three checkpoint formats exist:

* schema **2.0**: extraction output (``pdf_extractor.save_extraction_json``);
* schema **2.1**: 2.0 plus metadata enrichment (``metadata.save_enriched_json``);
* schema **2.2**: cleaned page Markdown (``cleaning.save_cleaned_json``, AFT-006).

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

import itertools
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from pathlib import PurePath
from typing import Annotated, Literal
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
