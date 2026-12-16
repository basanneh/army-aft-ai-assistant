"""Deterministic document- and page-level metadata enrichment (AFT-004).

Input is an AFT-003 ``ExtractionResult``; nothing is re-extracted and the
extracted Markdown is never modified. Output is an ``EnrichedDocument``:

* document metadata: official title, publication number/type/date, publisher,
  identifiers and a source-file fingerprint, each with provenance;
* page metadata: printed page label and chapter, each with provenance.

Evidence comes only from classified layout boxes (cover, title page, page
headers and footers) and deterministic patterns. Embedded PDF metadata is never
used for official fields: it describes the file, not the publication. Missing
values are ``None``; conflicts and fallbacks are reported as warnings.

Layout classes are model predictions. The rules below are tolerant of box
order and of missing boxes, but a misclassified box can still hide evidence.
"""

import hashlib
import logging
import os
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal
from urllib.parse import urlparse

from backend.ingestion.layout_text import BoxText, find_box_texts
from backend.ingestion.pdf_extractor import (
    ENRICHED_SCHEMA_VERSION,
    ExtractionResult,
    PageText,
    extraction_from_model,
    pymupdf_library,
    read_checkpoint_json,
    write_json_atomic,
)
from backend.ingestion.publication_patterns import (
    EXACT_DATE as _EXACT_DATE,
)
from backend.ingestion.publication_patterns import (
    MONTH_YEAR as _MONTH_YEAR,
)
from backend.ingestion.publication_patterns import (
    PUBLICATION_NUMBER as _PUBLICATION_NUMBER,
)
from backend.ingestion.publication_patterns import (
    PUBLICATION_TYPE_NAMES,
    DatePrecision,
    PrintedPageKind,
    parse_date,
    parse_label,
    parse_publication_number,
    slugify_identifier,
)
from backend.ingestion.publication_patterns import (
    roman_to_int as roman_to_int,  # re-exported (public API since AFT-004)
)
from backend.ingestion.schema import (
    ChapterModel,
    DocumentModel,
    EnrichedFileV21,
    InvalidExtractionFileError,
    PrintedPageModel,
    validate_checkpoint,
)

logger = logging.getLogger(__name__)


FingerprintBasis = Literal["supplied-pdf", "same-run", "extraction-record"]
ChapterMethod = Literal["printed-label", "heading-sequence"]

FRONT_MATTER_MAX_PAGES = 25
"""Upper bound on how many leading pages are searched for cover/title evidence."""

FRONT_MATTER_DEFAULT_PAGES = 10
"""Pages searched when the document has no chapter/arabic page labels at all."""

FOOTER_DATE_MIN_SHARE = 0.5
"""An exact date must appear in at least this share of labelled pages' footers."""

PUBLICATION_NUMBER_CONFLICT_SHARE = 0.2
"""Warn if the runner-up publication number appears this often vs the winner."""


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PrintedPage:
    """The page number printed on a page (not the physical PDF page number)."""

    label: str
    """As printed: ``xiii``, ``5-12``, ``A-2``, ``Glossary-1``, ``17``."""

    kind: PrintedPageKind
    prefix: str | None
    """Chapter number, appendix letter, or section name; ``None`` if not prefixed."""

    number: int
    """Number within the prefix; roman numerals converted (``xiii`` -> 13)."""

    source: str | None = None
    """Box class the label came from (``page-footer`` or ``page-header``)."""

    box_index: int | None = None
    """Index of that box on the page, for citation debugging."""


@dataclass(frozen=True, slots=True)
class Chapter:
    number: int
    title: str | None
    method: ChapterMethod
    """``printed-label`` (from the page's own ``N-M`` label) or
    ``heading-sequence`` (carried forward from the last chapter heading)."""

    inferred: bool
    """True when the page has no direct evidence of its chapter."""

    title_page_number: int | None
    """Physical page of the chapter's opening heading, if found."""


@dataclass(frozen=True, slots=True)
class PageMetadata:
    page_number: int
    printed_page: PrintedPage | None
    chapter: Chapter | None


@dataclass(frozen=True, slots=True)
class Provenance:
    source: str
    """Where the value came from, e.g. ``layout:title``, ``override``, ``code-map``."""

    page_number: int | None = None
    raw: str | None = None
    """The exact text the value was taken from, for audit."""


@dataclass(frozen=True, slots=True)
class PublicationDate:
    value: str
    """ISO date: ``2020-10-01`` (day precision) or ``2020-10`` (month precision)."""

    precision: DatePrecision


@dataclass(frozen=True, slots=True)
class SourceFingerprint:
    sha256: str
    verified: bool
    """True only when the hash matches a fingerprint recorded at extraction time."""

    basis: FingerprintBasis


@dataclass(frozen=True, slots=True)
class DocumentMetadata:
    document_id: str
    edition_id: str
    filename: str
    total_pages: int
    source_fingerprint: SourceFingerprint | None
    source_url: str | None
    title: str | None
    publication_number: str | None
    publication_type: str | None
    publication_type_name: str | None
    publication_date: PublicationDate | None
    publisher: str | None
    provenance: Mapping[str, Provenance]
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EnrichedDocument:
    extraction: ExtractionResult
    """The AFT-003 result, unchanged."""

    document: DocumentMetadata
    pages: tuple[PageMetadata, ...]

    def to_dict(self) -> dict[str, Any]:
        """Schema 2.1: the extraction's 2.0 dict plus enrichment keys."""
        base = self.extraction.to_dict()
        pages = base.pop("pages")
        for page_dict, meta in zip(pages, self.pages, strict=True):
            page_dict["printed_page"] = printed_page_to_dict(meta.printed_page)
            page_dict["chapter"] = chapter_to_dict(meta.chapter)
        return {
            **base,
            "schema_version": ENRICHED_SCHEMA_VERSION,
            "document": document_to_dict(self.document),
            "pages": pages,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EnrichedDocument":
        """Rebuild an enriched document from its JSON form (schema 2.1).

        Validated by ``schema.validate_checkpoint``, the same validation
        ``save_enriched_json`` applies before writing.

        Raises:
            InvalidExtractionFileError: The data is not a valid schema 2.1
                checkpoint. The message lists the problems found.
        """
        model = validate_checkpoint(data, error=InvalidExtractionFileError)
        if not isinstance(model, EnrichedFileV21):
            raise InvalidExtractionFileError(
                [
                    (
                        "schema_version",
                        f"expected an enriched checkpoint ({ENRICHED_SCHEMA_VERSION}), "
                        f"got {model.schema_version!r}; run enrichment first",
                    )
                ]
            )
        return cls(
            extraction=extraction_from_model(model),
            document=document_from_model(model.document),
            pages=tuple(
                PageMetadata(
                    page_number=page.page_number,
                    printed_page=printed_page_from_model(page.printed_page),
                    chapter=chapter_from_model(page.chapter),
                )
                for page in model.pages
            ),
        )


def printed_page_from_model(label: PrintedPageModel | None) -> PrintedPage | None:
    """Convert a validated printed-page wire model (schema 2.1 or 2.2)."""
    if label is None:
        return None
    return PrintedPage(
        label=label.label,
        kind=label.kind,
        prefix=label.prefix,
        number=label.number,
        source=label.source,
        box_index=label.box_index,
    )


def chapter_from_model(chapter: ChapterModel | None) -> Chapter | None:
    """Convert a validated chapter wire model (schema 2.1 or 2.2)."""
    if chapter is None:
        return None
    return Chapter(
        number=chapter.number,
        title=chapter.title,
        method=chapter.method,
        inferred=chapter.inferred,
        title_page_number=chapter.title_page_number,
    )


def document_from_model(doc: DocumentModel) -> DocumentMetadata:
    """Convert a validated document wire model (schema 2.1 or 2.2)."""
    fingerprint = doc.source_fingerprint
    date = doc.publication_date
    return DocumentMetadata(
        document_id=doc.document_id,
        edition_id=doc.edition_id,
        filename=doc.filename,
        total_pages=doc.total_pages,
        source_fingerprint=None
        if fingerprint is None
        else SourceFingerprint(
            sha256=fingerprint.sha256,
            verified=fingerprint.verified,
            basis=fingerprint.basis,
        ),
        source_url=doc.source_url,
        title=doc.title,
        publication_number=doc.publication_number,
        publication_type=doc.publication_type,
        publication_type_name=doc.publication_type_name,
        publication_date=None
        if date is None
        else PublicationDate(value=date.value, precision=date.precision),
        publisher=doc.publisher,
        provenance=MappingProxyType(
            {
                field: Provenance(item.source, item.page_number, item.raw)
                for field, item in doc.provenance.items()
            }
        ),
        warnings=tuple(doc.warnings),
    )


def load_enriched_json(path: str | Path) -> EnrichedDocument:
    """Load an enriched checkpoint file (schema 2.1).

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: The file is not valid JSON or not a valid
            schema 2.1 checkpoint.
    """
    return EnrichedDocument.from_dict(read_checkpoint_json(path))


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class MetadataOverrideError(ValueError):
    """An override names an unknown/derived field or has an invalid value."""


class SourceMismatchError(ValueError):
    """The supplied PDF cannot be the source of the extraction."""


class ProtectedPathError(ValueError):
    """The output path would overwrite an input (extraction JSON or PDF)."""


# ---------------------------------------------------------------------------
# Parsers (pure functions)
# ---------------------------------------------------------------------------

# "Army Techniques Publication No. 7-22.02": must start the box, so preceding
# words (e.g. "... Washington") are never swallowed into the name.
_TYPE_NAME = re.compile(
    r"(?P<name>[A-Z][A-Za-z]+(?:,?\s+(?:and\s+)?[A-Z][A-Za-z]+)*)\s+No\.\s*"
    r"(?P<num>\d[\d.\-]*\d|\d)\b"
)
_HEADQUARTERS_BLOCK = re.compile(r"Headquarters\b", re.IGNORECASE)
_WASHINGTON = re.compile(r"\bWashington\b", re.IGNORECASE)
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_PUBLISHER = re.compile(
    r"HEADQUARTERS,?\s+DEPARTMENT\s+OF\s+THE\s+(?:ARMY|NAVY|AIR\s+FORCE)",
    re.IGNORECASE,
)
_CHAPTER_HEADING = re.compile(r"Chapter\s+(\d{1,2})", re.IGNORECASE)


def parse_printed_label(text: str) -> PrintedPage | None:
    """Parse a printed page label. The whole (normalized) text must match."""
    parsed = parse_label(text)
    if parsed is None:
        return None
    kind, prefix, number = parsed
    return PrintedPage(label=text.strip(), kind=kind, prefix=prefix, number=number)


def parse_publication_date(text: str) -> PublicationDate | None:
    """Find a date in ``text``: an exact date if present, else month and year.

    Precision is preserved: "October 2020" -> ``2020-10``, never a made-up day.
    Impossible dates (e.g. 31 February) are rejected, not coerced.
    """
    parsed = parse_date(text)
    return None if parsed is None else PublicationDate(*parsed)


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file's bytes, streamed (constant memory for large PDFs)."""
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


# ---------------------------------------------------------------------------
# Printed page labels
# ---------------------------------------------------------------------------


def extract_printed_pages(
    pages: Sequence[PageText],
) -> tuple[tuple[PrintedPage | None, ...], list[str]]:
    """Find each page's printed label in its footer (or, failing that, header).

    A page gets a label only if exactly one distinct label-shaped box is found.
    Nothing is inferred for unlabelled pages (e.g. intentionally blank pages).
    """
    warnings: list[str] = []
    labels: list[PrintedPage | None] = []
    for page in pages:
        candidates = _label_candidates(page, "page-footer") or _label_candidates(
            page, "page-header"
        )
        distinct = {c.label for c in candidates}
        if len(distinct) > 1:
            warnings.append(
                f"page {page.page_number}: ambiguous printed page labels "
                f"{sorted(distinct)}; left unset"
            )
        labels.append(candidates[0] if len(distinct) == 1 else None)
    warnings.extend(_check_label_sequence(pages, labels))
    return tuple(labels), warnings


def _label_candidates(page: PageText, category: str) -> list[PrintedPage]:
    found = []
    for box_text in find_box_texts([page], {category}):
        parsed = parse_printed_label(box_text.text)
        if parsed is not None:
            found.append(replace(parsed, source=category, box_index=box_text.box.index))
    return found


def _check_label_sequence(
    pages: Sequence[PageText], labels: Sequence[PrintedPage | None]
) -> list[str]:
    """Warn (never correct) when numbering goes backwards within a sequence."""
    warnings = []
    last: dict[tuple[str, str | None], tuple[int, PrintedPage]] = {}
    for page, label in zip(pages, labels, strict=True):
        if label is None:
            continue
        key = (label.kind, label.prefix)
        if key in last and label.number <= last[key][1].number:
            previous_page, previous = last[key]
            warnings.append(
                f"page {page.page_number}: printed label {label.label!r} does not "
                f"follow {previous.label!r} on page {previous_page}"
            )
        last[key] = (page.page_number, label)
    return warnings


# ---------------------------------------------------------------------------
# Chapters
# ---------------------------------------------------------------------------

_HEADING_CLASSES = frozenset({"section-header", "title"})

# (opening page number, title heading text or None)
_Opening = tuple[int, str | None]


def extract_chapters(
    pages: Sequence[PageText], printed: Sequence[PrintedPage | None]
) -> tuple[tuple[Chapter | None, ...], list[str]]:
    """Assign chapters to pages.

    Primary: a page's ``N-M`` printed label gives chapter N; the title comes
    from chapter N's opening heading ("Chapter N" followed by a heading) on a
    page that is itself labelled ``N-M``.
    Fallback, only when the document has no ``N-M`` labels at all: carry the
    last opening heading forward (``heading-sequence``, ``inferred=True``) until
    the next one or until appendix/back-matter labels begin.

    The opening title is cross-checked against the chapter's running headers.
    If they conflict, the title is left unresolved (``None``) with a warning.
    """
    warnings: list[str] = []
    uses_labels = any(label and label.kind == "chapter" for label in printed)
    candidates = _find_chapter_openings(pages)
    openings = _select_openings(candidates, pages, printed, uses_labels, warnings)
    chapters = (
        _chapters_from_labels(printed, openings, warnings)
        if uses_labels
        else _chapters_from_sequence(pages, printed, openings)
    )
    chapters = _reconcile_titles(pages, chapters, warnings)
    warnings.extend(_check_running_headers(pages, chapters))
    return chapters, warnings


def _find_chapter_openings(pages: Sequence[PageText]) -> dict[int, list[_Opening]]:
    """Every "Chapter N" heading, with the heading that follows it, per chapter."""
    candidates: dict[int, list[_Opening]] = {}
    for page in pages:
        headings = find_box_texts([page], _HEADING_CLASSES)
        for position, heading in enumerate(headings):
            match = _CHAPTER_HEADING.fullmatch(heading.text)
            if not match:
                continue
            following = headings[position + 1] if position + 1 < len(headings) else None
            title = following.text if following and following.text else None
            candidates.setdefault(int(match.group(1)), []).append(
                (page.page_number, title)
            )
    return candidates


def _select_openings(
    candidates: Mapping[int, list[_Opening]],
    pages: Sequence[PageText],
    printed: Sequence[PrintedPage | None],
    uses_labels: bool,
    warnings: list[str],
) -> dict[int, _Opening]:
    """Pick one opening per chapter, preferring evidence the page labels support.

    With ``N-M`` labels, only a heading on a page labelled ``N-*`` counts, so a
    "Chapter N" line in the Contents (labelled ``iii``) is ignored. Without
    them, headings on front matter, appendix and back-matter pages are ignored.
    """
    label_by_page = {
        page.page_number: label for page, label in zip(pages, printed, strict=True)
    }
    openings: dict[int, _Opening] = {}
    for number, found in sorted(candidates.items()):

        def usable(opening: _Opening, number: int = number) -> bool:
            label = label_by_page.get(opening[0])
            if uses_labels:
                return (
                    label is not None
                    and label.kind == "chapter"
                    and label.prefix == str(number)
                )
            return label is None or label.kind not in ("roman", "appendix", "named")

        pool = [opening for opening in found if usable(opening)]
        for page_number, title in found:
            if (page_number, title) not in pool:
                label = label_by_page.get(page_number)
                shown = label.label if label else None
                warnings.append(
                    f"chapter {number}: ignoring 'Chapter {number}' heading on page "
                    f"{page_number} (labelled {shown!r}); not a chapter opening"
                )
        if not pool:
            continue
        if len(pool) > 1:
            warnings.extend(
                f"chapter {number}: another opening heading on page {page_number}; "
                f"keeping page {pool[0][0]}"
                for page_number, _ in pool[1:]
            )
        if pool[0][1] is None:
            warnings.append(
                f"chapter {number}: no title heading after 'Chapter {number}' "
                f"on page {pool[0][0]}"
            )
        openings[number] = pool[0]
    return openings


def _chapters_from_labels(
    printed: Sequence[PrintedPage | None],
    openings: Mapping[int, _Opening],
    warnings: list[str],
) -> tuple[Chapter | None, ...]:
    chapters: list[Chapter | None] = []
    missing_openings: set[int] = set()
    for label in printed:
        if label is None or label.kind != "chapter" or label.prefix is None:
            chapters.append(None)
            continue
        number = int(label.prefix)
        opening = openings.get(number)
        if opening is None:
            missing_openings.add(number)
        chapters.append(
            Chapter(
                number=number,
                title=opening[1] if opening else None,
                method="printed-label",
                inferred=False,
                title_page_number=opening[0] if opening and opening[1] else None,
            )
        )
    warnings.extend(
        f"chapter {number}: pages are labelled {number}-N but no opening heading "
        "was found; title unknown"
        for number in sorted(missing_openings)
    )
    return tuple(chapters)


def _chapters_from_sequence(
    pages: Sequence[PageText],
    printed: Sequence[PrintedPage | None],
    openings: Mapping[int, _Opening],
) -> tuple[Chapter | None, ...]:
    opening_pages = {
        page: (number, title) for number, (page, title) in openings.items()
    }
    chapters: list[Chapter | None] = []
    current: Chapter | None = None
    for page, label in zip(pages, printed, strict=True):
        if label is not None and label.kind in ("appendix", "named"):
            current = None  # back matter / appendices never belong to a chapter
        if page.page_number in opening_pages:
            number, title = opening_pages[page.page_number]
            current = Chapter(
                number=number,
                title=title,
                method="heading-sequence",
                inferred=True,
                title_page_number=page.page_number if title else None,
            )
        chapters.append(current)
    return tuple(chapters)


def _normalized(text: str) -> str:
    return " ".join(text.split()).casefold()


def _is_furniture_value(text: str) -> bool:
    """Header/footer text that is a page label, number, date or "Chapter N"."""
    return bool(
        _CHAPTER_HEADING.fullmatch(text)
        or parse_printed_label(text)
        or parse_publication_number(text)
        or parse_publication_date(text)
    )


def _running_title(pages: Sequence[PageText]) -> str | None:
    """The chapter title shown in a chapter's running headers, if reliable.

    Not every running header is a chapter title (some publications show
    section names). A header counts as chapter-title evidence only if the same
    text appears on at least two of the chapter's pages and on a strict
    majority of the pages that carry such a header.
    """
    per_text: Counter[str] = Counter()
    printed_form: dict[str, str] = {}
    pages_with_header = 0
    for page in pages:
        texts = {
            _normalized(box.text): box.text
            for box in find_box_texts([page], {"page-header"})
            if box.text and not _is_furniture_value(box.text)
        }
        if texts:
            pages_with_header += 1
        for key, text in texts.items():
            per_text[key] += 1
            printed_form.setdefault(key, text)
    if not per_text:
        return None
    key, count = per_text.most_common(1)[0]
    return printed_form[key] if count >= 2 and count * 2 > pages_with_header else None


def _reconcile_titles(
    pages: Sequence[PageText],
    chapters: Sequence[Chapter | None],
    warnings: list[str],
) -> tuple[Chapter | None, ...]:
    """Leave a chapter's title unresolved when its running headers contradict it."""
    pages_by_chapter: dict[int, list[PageText]] = {}
    for page, chapter in zip(pages, chapters, strict=True):
        if chapter is not None:
            pages_by_chapter.setdefault(chapter.number, []).append(page)
    unresolved: set[int] = set()
    for number, chapter_pages in sorted(pages_by_chapter.items()):
        title = next(c.title for c in chapters if c and c.number == number)
        running = _running_title(chapter_pages)
        if title and running and _normalized(title) != _normalized(running):
            warnings.append(
                f"chapter {number}: opening heading {title!r} disagrees with running "
                f"header {running!r}; title left unresolved"
            )
            unresolved.add(number)
    return tuple(
        replace(chapter, title=None, title_page_number=None)
        if chapter is not None and chapter.number in unresolved
        else chapter
        for chapter in chapters
    )


def _check_running_headers(
    pages: Sequence[PageText], chapters: Sequence[Chapter | None]
) -> list[str]:
    """A running header naming a *different* chapter is a warning."""
    titles = {
        _normalized(chapter.title): chapter.number
        for chapter in chapters
        if chapter is not None and chapter.title
    }
    warnings = []
    for page, chapter in zip(pages, chapters, strict=True):
        if chapter is None:
            continue
        for header in find_box_texts([page], {"page-header"}):
            match = _CHAPTER_HEADING.fullmatch(header.text)
            named = (
                int(match.group(1)) if match else titles.get(_normalized(header.text))
            )
            if named is not None and named != chapter.number:
                warnings.append(
                    f"page {page.page_number}: running header {header.text!r} "
                    f"disagrees with chapter {chapter.number}"
                )
    return warnings


# ---------------------------------------------------------------------------
# Publication metadata
# ---------------------------------------------------------------------------

_FRONT_CLASSES = frozenset({"title", "section-header", "page-header", "text"})
_FURNITURE_CLASSES = frozenset({"page-header", "page-footer"})


@dataclass(frozen=True, slots=True)
class _Resolved:
    value: Any
    provenance: Provenance | None


_UNRESOLVED = _Resolved(None, None)


def _front_matter(
    pages: Sequence[PageText], printed: Sequence[PrintedPage | None]
) -> Sequence[PageText]:
    """Leading pages before the first chapter/arabic-numbered page (capped).

    Always includes at least the first page: a cover may itself carry page "1".
    """
    for index, label in enumerate(printed):
        if label is not None and label.kind in ("chapter", "arabic"):
            return pages[: max(1, min(index, FRONT_MATTER_MAX_PAGES))]
    return pages[:FRONT_MATTER_DEFAULT_PAGES]


def _evidence(source: str, box: BoxText) -> Provenance:
    return Provenance(source=source, page_number=box.page_number, raw=box.raw.strip())


def _resolve_publication_number(
    pages: Sequence[PageText], front: Sequence[PageText], warnings: list[str]
) -> _Resolved:
    counts: Counter[str] = Counter()
    first_seen: dict[str, BoxText] = {}
    for box in find_box_texts(pages, _FURNITURE_CLASSES):
        if parsed := parse_publication_number(box.text):
            counts[parsed[1]] += 1
            first_seen.setdefault(parsed[1], box)
    if counts:
        ranked = counts.most_common()
        winner, winner_count = ranked[0]
        if (
            len(ranked) > 1
            and ranked[1][1] > PUBLICATION_NUMBER_CONFLICT_SHARE * winner_count
        ):
            warnings.append(
                f"publication number: {winner!r} ({winner_count} boxes) competes "
                f"with {ranked[1][0]!r} ({ranked[1][1]} boxes); using {winner!r}"
            )
        return _Resolved(
            winner, _evidence("page-furniture-consensus", first_seen[winner])
        )
    for box in find_box_texts(front, {"page-header", "title", "section-header"}):
        if parsed := parse_publication_number(box.text):
            return _Resolved(
                parsed[1], _evidence(f"front-matter:{box.box.category}", box)
            )
    warnings.append("publication number: not found")
    return _UNRESOLVED


def _resolve_title(front: Sequence[PageText], warnings: list[str]) -> _Resolved:
    titles = [box for box in find_box_texts(front, {"title"}) if box.text]
    if titles:
        distinct = {box.text.casefold() for box in titles}
        if len(distinct) > 1:
            warnings.append(
                f"title: {len(distinct)} different title boxes in front matter; "
                f"using the first (page {titles[0].page_number})"
            )
        return _Resolved(titles[0].text, _evidence("layout:title", titles[0]))
    first_page = front[:1]
    candidates = [
        box
        for box in find_box_texts(first_page, {"section-header"})
        if box.text.isupper()
        and not _PUBLISHER.search(box.text)
        and not parse_publication_number(box.text)
        and not parse_publication_date(box.text)
    ]
    if candidates:
        best = max(candidates, key=lambda box: len(box.text))
        warnings.append(
            "title: no 'title' layout box; using the longest upper-case section "
            f"header on page {best.page_number}"
        )
        return _Resolved(best.text, _evidence("layout:section-header-fallback", best))
    warnings.append("title: not found")
    return _UNRESOLVED


def _resolve_publication_date(
    pages: Sequence[PageText],
    front: Sequence[PageText],
    printed: Sequence[PrintedPage | None],
    warnings: list[str],
) -> _Resolved:
    """Title-page block > footer consensus (exact dates) vs cover month-year.

    The title-page block is a front-matter box that *starts* with
    "Headquarters" and names the issuing location ("Washington, DC"); only a
    date after that location counts, so dates of other publications quoted in
    body text are never taken as this publication's date.
    """
    title_block = _UNRESOLVED
    for box in find_box_texts(front, _FRONT_CLASSES):
        location = _WASHINGTON.search(box.text)
        if _HEADQUARTERS_BLOCK.match(box.text) and location:
            parsed = parse_publication_date(box.text[location.end() :])
            if parsed is not None and parsed.precision == "day":
                title_block = _Resolved(parsed, _evidence("title-page-block", box))
                break

    footer = _UNRESOLVED
    counts: Counter[str] = Counter()
    first_seen: dict[str, BoxText] = {}
    for page in pages:
        seen_on_page: set[str] = set()
        for box in find_box_texts([page], {"page-footer"}):
            parsed = parse_publication_date(box.text)
            if parsed is None or parsed.precision != "day":
                continue
            if parsed.value not in seen_on_page:  # count once per page
                seen_on_page.add(parsed.value)
                counts[parsed.value] += 1
                first_seen.setdefault(parsed.value, box)
    labelled = sum(label is not None for label in printed)
    if counts and labelled:
        value, count = counts.most_common(1)[0]
        if count >= FOOTER_DATE_MIN_SHARE * labelled:
            footer = _Resolved(
                PublicationDate(value, "day"),
                _evidence("page-footer-consensus", first_seen[value]),
            )

    month = _UNRESOLVED
    for box in find_box_texts(front, {"section-header", "title"}):
        parsed = parse_publication_date(box.text)
        if parsed is not None and _MONTH_YEAR.fullmatch(box.text):
            month = _Resolved(parsed, _evidence("cover:month-year", box))
            break

    exact = title_block if title_block.value else footer
    if title_block.value and footer.value and title_block.value != footer.value:
        warnings.append(
            f"publication date: title page says {title_block.value.value}, footers "
            f"say {footer.value.value}; using the title page"
        )
    if exact.value and month.value and exact.value.value[:7] != month.value.value:
        warnings.append(
            f"publication date: exact date {exact.value.value} conflicts with "
            f"{month.value.value} on the cover; using month precision"
        )
        return month
    if exact.value:
        return exact
    if month.value:
        return month
    warnings.append("publication date: not found")
    return _UNRESOLVED


def _resolve_publisher(front: Sequence[PageText], warnings: list[str]) -> _Resolved:
    for box in find_box_texts(front, _FRONT_CLASSES):
        if match := _PUBLISHER.search(box.text):
            return _Resolved(
                match.group(0), _evidence(f"front-matter:{box.box.category}", box)
            )
    warnings.append("publisher: not found")
    return _UNRESOLVED


def _resolve_type_name(
    front: Sequence[PageText],
    type_code: str | None,
    number: str | None,
    warnings: list[str],
) -> _Resolved:
    """Type name as printed ("... No. 7-22.02"), else from the code map.

    A printed name that contradicts the type code (e.g. "Army Regulation" for
    an FM) is not trusted: the code map wins and a warning is recorded, the
    same consistency rule that overrides must satisfy.
    """
    expected = PUBLICATION_TYPE_NAMES.get(type_code or "")
    if number is not None:
        numeric = number.split(" ")[-1]
        for box in find_box_texts(front, _FRONT_CLASSES):
            match = _TYPE_NAME.match(box.text)
            if not match or match["num"] != numeric:
                continue
            if expected is not None and match["name"].casefold() != expected.casefold():
                warnings.append(
                    f"publication type name: printed {match['name']!r} on page "
                    f"{box.page_number} contradicts type {type_code!r}; using "
                    f"{expected!r}"
                )
                break
            return _Resolved(
                match["name"], _evidence(f"front-matter:{box.box.category}", box)
            )
    if type_code in PUBLICATION_TYPE_NAMES:
        return _Resolved(
            PUBLICATION_TYPE_NAMES[type_code],
            Provenance(source="code-map", raw=type_code),
        )
    return _UNRESOLVED


# ---------------------------------------------------------------------------
# Overrides
# ---------------------------------------------------------------------------

OVERRIDABLE_FIELDS = frozenset(
    {
        "title",
        "publisher",
        "publication_number",
        "publication_type_name",
        "publication_date",
        "source_url",
    }
)
_DERIVED_FIELDS: Mapping[str, str] = MappingProxyType(
    {
        "publication_type": "override publication_number instead",
        "document_id": "override publication_number instead",
        "edition_id": "override publication_number or publication_date instead",
        "source_fingerprint": "it is computed from the PDF file",
        "sha256": "it is computed from the PDF file",
        "filename": "it comes from the extraction",
        "total_pages": "it comes from the extraction",
    }
)


def parse_override_args(items: Sequence[str]) -> dict[str, str]:
    """Parse CLI ``FIELD=VALUE`` items; reject malformed or repeated fields."""
    overrides: dict[str, str] = {}
    for item in items:
        field, separator, value = item.partition("=")
        field = field.strip()
        if not separator or not field:
            raise MetadataOverrideError(f"override {item!r} must be FIELD=VALUE")
        if field in overrides:
            raise MetadataOverrideError(f"override {field!r} given more than once")
        overrides[field] = value
    return overrides


def merge_source_url(
    overrides: Mapping[str, str] | None, source_url: str | None
) -> dict[str, str]:
    """Combine ``source_url`` with ``overrides``; reject it if given in both."""
    merged = dict(overrides or {})
    if source_url is not None:
        if "source_url" in merged:
            raise MetadataOverrideError(
                "source_url given twice (as --source-url and as an override)"
            )
        merged["source_url"] = source_url
    return merged


def validate_overrides(overrides: Mapping[str, str]) -> dict[str, Any]:
    """Validate overrides and parse typed values.

    Returns a dict with the same keys; ``publication_date`` becomes a
    ``PublicationDate``. Raises ``MetadataOverrideError`` on any problem.
    """
    parsed: dict[str, Any] = {}
    for field, raw_value in overrides.items():
        if field in _DERIVED_FIELDS:
            raise MetadataOverrideError(
                f"cannot override derived field {field!r}: {_DERIVED_FIELDS[field]}"
            )
        if field not in OVERRIDABLE_FIELDS:
            allowed = ", ".join(sorted(OVERRIDABLE_FIELDS))
            raise MetadataOverrideError(
                f"unknown override field {field!r} (allowed: {allowed})"
            )
        value = " ".join(str(raw_value).split())
        if not value:
            raise MetadataOverrideError(f"override {field!r} is empty")
        if field == "publication_number":
            match = _PUBLICATION_NUMBER.fullmatch(value)
            if not match:
                raise MetadataOverrideError(
                    f"publication_number {value!r} is not a recognized publication "
                    "number (e.g. 'ATP 7-22.02', 'FM 3-0', 'AR 350-1')"
                )
            value = parse_publication_number(value)[1]  # type: ignore[index]
        elif field == "publication_date":
            date = parse_publication_date(value)
            if date is None or not (
                _EXACT_DATE.fullmatch(value) or _MONTH_YEAR.fullmatch(value)
            ):
                raise MetadataOverrideError(
                    f"publication_date {value!r} must be like '1 October 2020' or "
                    "'October 2020'"
                )
            parsed[field] = date
            continue
        elif field == "source_url":
            url = urlparse(value)
            if url.scheme not in ("http", "https") or not url.netloc:
                raise MetadataOverrideError(
                    f"source_url {value!r} must be an absolute http(s) URL"
                )
        parsed[field] = value
    return parsed


def _apply_override(
    field: str,
    overrides: Mapping[str, Any],
    evidence: _Resolved,
    warnings: list[str],
) -> _Resolved:
    if field not in overrides:
        return evidence
    value = overrides[field]
    if evidence.value is not None and evidence.value != value:
        shown = getattr(evidence.value, "value", evidence.value)
        warnings.append(
            f"{field}: override {getattr(value, 'value', value)!r} replaces "
            f"printed evidence {shown!r}"
        )
    return _Resolved(value, Provenance(source="override"))


# ---------------------------------------------------------------------------
# Document metadata, identifiers and fingerprint
# ---------------------------------------------------------------------------


def extract_document_metadata(
    result: ExtractionResult,
    printed: Sequence[PrintedPage | None],
    *,
    fingerprint: SourceFingerprint | None = None,
    overrides: Mapping[str, str] | None = None,
    warnings: list[str] | None = None,
) -> DocumentMetadata:
    """Resolve document-level metadata with precedence and provenance.

    Precedence per field: explicit override > printed evidence (cover, title
    page, page furniture) > derived (code map, filename) > ``None``. Embedded
    PDF metadata is never used. Derived fields are computed after overrides are
    applied, so they always agree with the final values.
    """
    return _document_metadata(
        result,
        printed,
        fingerprint=fingerprint,
        parsed_overrides=validate_overrides(overrides or {}),
        warnings=[] if warnings is None else warnings,
    )


def _document_metadata(
    result: ExtractionResult,
    printed: Sequence[PrintedPage | None],
    *,
    fingerprint: SourceFingerprint | None,
    parsed_overrides: Mapping[str, Any],
    warnings: list[str],
) -> DocumentMetadata:
    """``extract_document_metadata`` with overrides already validated."""
    pages = result.pages
    front = _front_matter(pages, printed)

    number = _apply_override(
        "publication_number",
        parsed_overrides,
        _resolve_publication_number(pages, front, warnings),
        warnings,
    )
    type_code = number.value.rsplit(" ", 1)[0] if number.value else None
    type_name = _resolve_type_name(front, type_code, number.value, warnings)
    if "publication_type_name" in parsed_overrides:
        expected = PUBLICATION_TYPE_NAMES.get(type_code or "")
        given = parsed_overrides["publication_type_name"]
        if expected is not None and given.casefold() != expected.casefold():
            raise MetadataOverrideError(
                f"publication_type_name {given!r} contradicts publication type "
                f"{type_code!r} ({expected!r})"
            )
        type_name = _apply_override(
            "publication_type_name", parsed_overrides, type_name, warnings
        )
    title = _apply_override(
        "title", parsed_overrides, _resolve_title(front, warnings), warnings
    )
    date = _apply_override(
        "publication_date",
        parsed_overrides,
        _resolve_publication_date(pages, front, printed, warnings),
        warnings,
    )
    publisher = _apply_override(
        "publisher", parsed_overrides, _resolve_publisher(front, warnings), warnings
    )
    source_url = _apply_override("source_url", parsed_overrides, _UNRESOLVED, warnings)

    provenance: dict[str, Provenance] = {}
    if number.value:
        document_id = slugify_identifier(number.value)
        provenance["document_id"] = Provenance("derived:publication_number")
    else:
        document_id = slugify_identifier(Path(result.filename).stem)
        provenance["document_id"] = Provenance("filename", raw=result.filename)
        warnings.append(
            f"document_id: derived from the filename ({document_id!r}); it will "
            "change if the file is renamed"
        )

    if date.value:
        edition_id = f"{document_id}@{date.value.value}"
        provenance["edition_id"] = Provenance("derived:publication_date")
    elif fingerprint is not None:
        edition_id = f"{document_id}@sha256:{fingerprint.sha256[:12]}"
        provenance["edition_id"] = Provenance("derived:source_fingerprint")
    else:
        edition_id = f"{document_id}@unknown"
        provenance["edition_id"] = Provenance("unresolved")
        warnings.append("edition_id: no publication date or fingerprint available")

    resolved = {
        "title": title,
        "publication_number": number,
        "publication_type_name": type_name,
        "publication_date": date,
        "publisher": publisher,
        "source_url": source_url,
    }
    for field, item in resolved.items():
        if item.provenance is not None:
            provenance[field] = item.provenance
    if type_code is not None:
        provenance["publication_type"] = Provenance("derived:publication_number")

    return DocumentMetadata(
        document_id=document_id,
        edition_id=edition_id,
        filename=result.filename,
        total_pages=result.total_pages,
        source_fingerprint=fingerprint,
        source_url=source_url.value,
        title=title.value,
        publication_number=number.value,
        publication_type=type_code,
        publication_type_name=type_name.value,
        publication_date=date.value,
        publisher=publisher.value,
        provenance=MappingProxyType(provenance),
        warnings=tuple(warnings),
    )


def _normalize_sha256(value: str, name: str) -> str:
    normalized = value.strip().lower()
    if not _SHA256_HEX.fullmatch(normalized):
        raise ValueError(f"{name} is not a SHA-256 hex digest: {value!r}")
    return normalized


def fingerprint_source(
    result: ExtractionResult,
    pdf_path: str | Path | None,
    *,
    pre_extraction_sha256: str | None = None,
    recorded_sha256: str | None = None,
    warnings: list[str] | None = None,
) -> SourceFingerprint | None:
    """Hash the source PDF and say how far its identity is established.

    Two different checks, never confused:

    * **Verification** (``verified=True``, basis ``extraction-record``): the
      hash equals ``recorded_sha256``, a fingerprint recorded when the
      extraction was made. AFT-003 extractions do not record one yet.
    * **Same-run integrity** (basis ``same-run``, still ``verified=False``):
      the hash equals ``pre_extraction_sha256``, taken just before extracting
      in the same run, so the file did not change in between. It does not
      verify the file against any earlier record.

    Checkpoint schemas 2.0/2.1 cannot substantiate ``verified=True`` (they
    record no extraction fingerprint), so ``save_enriched_json`` rejects it
    (AFT-005 M-2). Verification is available in memory only until the
    extraction format records a fingerprint.

    Otherwise the supplied PDF is hashed and reported as unverified
    (``supplied-pdf``). Filename and page-count checks catch obvious mix-ups
    only.

    Raises:
        SourceMismatchError: The PDF cannot be opened, its page count differs
            from the extraction, it changed since ``pre_extraction_sha256`` was
            taken, or its hash differs from ``recorded_sha256``.
        ValueError: A given fingerprint is not a SHA-256 hex digest.
        PDFDependencyError: A PDF is given but PyMuPDF is not installed.
    """
    warnings = [] if warnings is None else warnings
    if recorded_sha256 is not None:
        recorded_sha256 = _normalize_sha256(recorded_sha256, "recorded_sha256")
    if pre_extraction_sha256 is not None:
        pre_extraction_sha256 = _normalize_sha256(
            pre_extraction_sha256, "pre_extraction_sha256"
        )
    if pdf_path is None:
        if recorded_sha256 is not None:
            return SourceFingerprint(recorded_sha256, False, "extraction-record")
        warnings.append("source_fingerprint: no PDF supplied; not computed")
        return None

    path = Path(pdf_path)
    pymupdf = pymupdf_library()  # imported only when a PDF is opened
    try:
        with pymupdf.open(path, filetype="pdf") as doc:
            page_count = doc.page_count
    except (RuntimeError, pymupdf.mupdf.FzErrorBase) as exc:
        raise SourceMismatchError(f"cannot open source PDF {path}: {exc}") from exc
    if page_count != result.total_pages:
        raise SourceMismatchError(
            f"{path} has {page_count} pages but the extraction has "
            f"{result.total_pages}; it is not the extraction's source"
        )
    if path.name != result.filename:
        warnings.append(
            f"source PDF name {path.name!r} differs from the extraction's "
            f"filename {result.filename!r}"
        )

    sha256 = sha256_file(path)
    if pre_extraction_sha256 is not None and sha256 != pre_extraction_sha256:
        raise SourceMismatchError(
            f"{path} changed during the run: SHA-256 before extraction "
            f"{pre_extraction_sha256[:12]}..., now {sha256[:12]}..."
        )
    if recorded_sha256 is not None:
        if sha256 != recorded_sha256:
            raise SourceMismatchError(
                f"{path} SHA-256 {sha256[:12]}... does not match the extraction's "
                f"recorded fingerprint {recorded_sha256[:12]}..."
            )
        return SourceFingerprint(sha256, True, "extraction-record")
    if pre_extraction_sha256 is not None:
        warnings.append(
            "source_fingerprint: PDF unchanged since extraction began (same-run "
            "integrity check) but NOT verified against a recorded fingerprint"
        )
        return SourceFingerprint(sha256, False, "same-run")
    warnings.append(
        "source_fingerprint: computed from the supplied PDF but NOT verified "
        "(the extraction records no fingerprint to compare against)"
    )
    return SourceFingerprint(sha256, False, "supplied-pdf")


# ---------------------------------------------------------------------------
# Orchestration and serialization
# ---------------------------------------------------------------------------


def enrich(
    result: ExtractionResult,
    pdf_path: str | Path | None = None,
    *,
    source_url: str | None = None,
    overrides: Mapping[str, str] | None = None,
    pre_extraction_sha256: str | None = None,
    recorded_sha256: str | None = None,
) -> EnrichedDocument:
    """Enrich an extraction result with document and page metadata.

    ``result`` is not modified (all models are immutable). ``source_url`` is a
    convenience for ``overrides={"source_url": ...}``. See ``fingerprint_source``
    for ``pre_extraction_sha256`` (same-run integrity) and ``recorded_sha256``
    (verification).

    Raises:
        MetadataOverrideError: An override is invalid or contradictory.
        SourceMismatchError: The supplied PDF cannot be the extraction's source.
        ValueError: A given fingerprint is not a SHA-256 hex digest.
    """
    started = time.perf_counter()
    # Validated once, before any expensive work.
    parsed_overrides = validate_overrides(merge_source_url(overrides, source_url))

    warnings: list[str] = []
    fingerprint = fingerprint_source(
        result,
        pdf_path,
        pre_extraction_sha256=pre_extraction_sha256,
        recorded_sha256=recorded_sha256,
        warnings=warnings,
    )
    printed, label_warnings = extract_printed_pages(result.pages)
    chapters, chapter_warnings = extract_chapters(result.pages, printed)
    warnings.extend(label_warnings)
    warnings.extend(chapter_warnings)
    document = _document_metadata(
        result,
        printed,
        fingerprint=fingerprint,
        parsed_overrides=parsed_overrides,
        warnings=warnings,
    )
    pages = tuple(
        PageMetadata(page.page_number, label, chapter)
        for page, label, chapter in zip(result.pages, printed, chapters, strict=True)
    )
    for warning in document.warnings:
        logger.warning("%s: %s", result.filename, warning)
    logger.info(
        "Enriched %s: %s, %d/%d pages labelled, %d with chapters, %d warnings (%.2f s)",
        result.filename,
        document.edition_id,
        sum(p.printed_page is not None for p in pages),
        len(pages),
        sum(p.chapter is not None for p in pages),
        len(document.warnings),
        time.perf_counter() - started,
    )
    return EnrichedDocument(extraction=result, document=document, pages=pages)


def ensure_distinct_paths(
    output_path: str | Path, protected: Sequence[str | Path | None]
) -> None:
    """Refuse an output path that resolves to any protected input path.

    Catches relative paths, ``..`` segments, symlinks (``resolve``) and hard
    links (``samefile``).

    Raises:
        ProtectedPathError: ``output_path`` is the same file as a protected path.
    """
    output = Path(output_path)
    for item in protected:
        if item is None:
            continue
        other = Path(item)
        same = output.resolve() == other.resolve() or (
            output.exists() and other.exists() and os.path.samefile(output, other)
        )
        if same:
            raise ProtectedPathError(
                f"refusing to write {output}: it is the input file {other}"
            )


def save_enriched_json(
    document: EnrichedDocument,
    output_path: str | Path,
    *,
    protected: Sequence[str | Path | None] = (),
) -> Path:
    """Write an enriched document atomically, never over a protected input.

    The data is validated with the same rules ``load_enriched_json`` applies,
    before anything is written, so an invalid document never replaces a valid
    file.

    Raises:
        ProtectedPathError: ``output_path`` is one of ``protected``.
        SchemaValidationError: The document does not satisfy the schema (a bug).
        OSError: The output location cannot be created or written.
    """
    ensure_distinct_paths(output_path, protected)
    data = document.to_dict()
    validate_checkpoint(data)
    path = write_json_atomic(data, output_path)
    logger.info("Wrote enriched JSON: %s", path)
    return path


def printed_page_to_dict(label: PrintedPage | None) -> dict[str, Any] | None:
    """Wire form of a printed page label (schemas 2.1 and 2.2)."""
    if label is None:
        return None
    return {
        "label": label.label,
        "kind": label.kind,
        "prefix": label.prefix,
        "number": label.number,
        "source": label.source,
        "box_index": label.box_index,
    }


def chapter_to_dict(chapter: Chapter | None) -> dict[str, Any] | None:
    """Wire form of a chapter (schemas 2.1 and 2.2)."""
    if chapter is None:
        return None
    return {
        "number": chapter.number,
        "title": chapter.title,
        "method": chapter.method,
        "inferred": chapter.inferred,
        "title_page_number": chapter.title_page_number,
    }


def document_to_dict(document: DocumentMetadata) -> dict[str, Any]:
    """Wire form of the document block (schemas 2.1 and 2.2)."""
    fingerprint = document.source_fingerprint
    date = document.publication_date
    return {
        "document_id": document.document_id,
        "edition_id": document.edition_id,
        "filename": document.filename,
        "total_pages": document.total_pages,
        "source_fingerprint": None
        if fingerprint is None
        else {
            "sha256": fingerprint.sha256,
            "verified": fingerprint.verified,
            "basis": fingerprint.basis,
        },
        "source_url": document.source_url,
        "title": document.title,
        "publication_number": document.publication_number,
        "publication_type": document.publication_type,
        "publication_type_name": document.publication_type_name,
        "publication_date": None
        if date is None
        else {"value": date.value, "precision": date.precision},
        "publisher": document.publisher,
        "provenance": {
            field: {"source": p.source, "page_number": p.page_number, "raw": p.raw}
            for field, p in document.provenance.items()
        },
        "warnings": list(document.warnings),
    }
