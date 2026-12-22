"""Golden dataset schema for retrieval evaluation (AFT-015, step 1).

Ground truth is anchored to the **source text**, not to chunks. Evidence is
given as page-local character ranges ``[start, end)`` (Unicode code points)
in the cleaned page Markdown of one cleaned checkpoint (schema 2.2), which is
identified by the SHA-256 of its file. ``ChunkSpan`` and the
``aft.chunks.source_spans`` column use the same coordinates, so any chunking
of that cleaned text can later be judged against the same labels.

Semantics:

- ``evidence``: complete evidence means **every essential requirement** is
  satisfied; ``supporting`` requirements are optional context.
- ``alternatives``: any one span satisfies its requirement (a fact stated in
  more than one place).
- ``segments``: one span is one or more page-local pieces on consecutive
  pages (evidence that crosses a page break).
- Relevance is a human judgment. No similarity score or chunk id appears in
  the schema (unknown keys are rejected).

Overlap between a retrieved chunk and a golden span is **not** by itself
sufficient coverage: later evaluation must measure the union of retrieved
intervals against each span, counting overlapping chunks once. Metrics are not
part of this module.

Validation is deterministic and runs in phases:

1. Parse: bounded read, UTF-8, duplicate JSON keys rejected.
2. Structure: strict Pydantic models (no coercion, unknown keys rejected).
3. Consistency: identifiers, normalized query text, offsets and lengths,
   page bounds, editions, alternatives, review rules.
4. Source verification (separate, needs the cleaned checkpoints): identity,
   versions and exact text at every offset.

Source verification proves that the text is at the stated offsets. It does
**not** prove that the text is relevant to the query: that is the reviewed
human judgment recorded in ``review``.

Query and evidence text are untrusted document content: error messages carry
only locations and identifiers, never the text.
"""

from __future__ import annotations

import datetime
import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, Field, PositiveInt, ValidationError
from pydantic.types import NonNegativeInt

from backend.ingestion.cleaning import CleanedDocument, read_bounded_bytes
from backend.ingestion.pdf_extractor import parse_checkpoint_json
from backend.ingestion.schema import (
    InvalidExtractionFileError,
    NonBlankStr,
    Problem,
    SchemaValidationError,
    TrimmedStr,
    _location,
    _may_contain_surrogate,
    _Strict,
    _surrogate_problems,
)

GOLDEN_SCHEMA_VERSION = "aft-015-golden/1"
MAX_GOLDEN_BYTES = 8 * 1024 * 1024
MAX_QUERY_CHARS = 1000
MAX_EVIDENCE_CHARS = 20_000

CATEGORIES = (
    "direct-exercise",
    "modified-exercise",
    "exercise-order",
    "drill-group",
    "instructional-detail",
    "terminology",
    "comparison",
)
DIFFICULTIES = ("easy", "medium", "hard")
SPLITS = ("development", "holdout")
RELEVANCE = ("essential", "supporting")


class GoldenDatasetError(SchemaValidationError):
    """The golden dataset is malformed, inconsistent or does not match its
    source. ``problems`` hold locations and ids only, never document text."""

    def __init__(
        self,
        problems: Sequence[Problem] | str,
        *,
        consistency_checked: bool = True,
        heading: str = "Invalid golden dataset",
    ) -> None:
        super().__init__(
            problems, consistency_checked=consistency_checked, heading=heading
        )


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------

_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _no_control_characters(value: str) -> str:
    if _CONTROL.search(value):
        raise ValueError("must not contain control characters (such as newlines)")
    return value


def _calendar_date(value: str) -> str:
    try:
        parsed = datetime.date.fromisoformat(value)
    except ValueError:
        raise ValueError("must be a valid calendar date (YYYY-MM-DD)") from None
    if parsed.isoformat() != value:
        raise ValueError("must be a valid calendar date (YYYY-MM-DD)")
    return value


_Id = Annotated[
    str, Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$", min_length=1, max_length=64)
]
_Handle = Annotated[
    str,
    Field(pattern=r"^[a-z0-9]+(?:[-_.][a-z0-9]+)*$", min_length=1, max_length=64),
]
_Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_ShortText = Annotated[TrimmedStr, Field(max_length=200)]
_QueryText = Annotated[
    TrimmedStr,
    Field(max_length=MAX_QUERY_CHARS),
    AfterValidator(_no_control_characters),
]
_EvidenceText = Annotated[NonBlankStr, Field(max_length=MAX_EVIDENCE_CHARS)]
_Date = Annotated[
    str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$"), AfterValidator(_calendar_date)
]


class TextBasis(_Strict):
    """The text that offsets refer to: one cleaned checkpoint file."""

    checkpoint: Literal["cleaned"]
    schema_version: Literal["2.2"]
    cleaning_rules_version: Literal["1"]
    sha256: _Sha256
    """SHA-256 of the cleaned checkpoint file's bytes."""


class SourceDocument(_Strict):
    document_id: _Id
    edition_id: _ShortText
    publication_number: _ShortText
    source_pdf_sha256: _Sha256
    total_pages: PositiveInt
    text_basis: TextBasis


class EvidenceSegment(_Strict):
    """``[start, end)`` in one page's cleaned Markdown, and its exact text."""

    page_number: PositiveInt
    """Physical PDF page (1-based), as in ``ChunkSpan``."""
    printed_page: _ShortText | None
    """Printed page label (such as ``5-9``), for people; verified if given."""
    start: NonNegativeInt
    end: PositiveInt
    text: _EvidenceText


class EvidenceSpan(_Strict):
    edition_id: _ShortText
    segments: list[EvidenceSegment] = Field(min_length=1, max_length=5)


class EvidenceRequirement(_Strict):
    requirement_id: _Id
    label: _ShortText
    """A short paraphrase of what this evidence establishes."""
    relevance: Literal["essential", "supporting"]
    alternatives: list[EvidenceSpan] = Field(min_length=1, max_length=10)


class Review(_Strict):
    status: Literal["draft", "reviewed"]
    labeled_by: _Handle
    reviewed_by: _Handle | None
    reviewed_on: _Date | None


class GoldenQuery(_Strict):
    query_id: _Id
    query: _QueryText
    category: Literal[CATEGORIES]  # type: ignore[valid-type]
    difficulty: Literal[DIFFICULTIES]  # type: ignore[valid-type]
    split: Literal[SPLITS]  # type: ignore[valid-type]
    evidence: list[EvidenceRequirement] = Field(min_length=1, max_length=20)
    review: Review

    @property
    def essential(self) -> tuple[EvidenceRequirement, ...]:
        """The requirements that must all be satisfied for complete evidence."""
        return tuple(r for r in self.evidence if r.relevance == "essential")


class GoldenDataset(_Strict):
    schema_version: Literal["aft-015-golden/1"]
    dataset_id: _Id
    description: Annotated[TrimmedStr, Field(max_length=2000)]
    sources: list[SourceDocument] = Field(min_length=1, max_length=50)
    queries: list[GoldenQuery] = Field(min_length=1, max_length=5000)


# ---------------------------------------------------------------------------
# Consistency
# ---------------------------------------------------------------------------


def normalized_query(text: str) -> str:
    """Case-folded, whitespace-collapsed query text, for duplicate detection.

    Catches exact normalized duplicates only, not paraphrases: it is not a
    defense against semantic leakage between development and holdout.
    """
    return " ".join(text.casefold().split())


def _query_location(index: int, query: GoldenQuery) -> str:
    return f"queries[{index}] ({query.query_id})"


def _span_key(span: EvidenceSpan) -> tuple[Any, ...]:
    return (
        span.edition_id,
        tuple((s.page_number, s.start, s.end) for s in span.segments),
    )


def _dataset_problems(dataset: GoldenDataset) -> list[Problem]:
    problems: list[Problem] = []
    sources: dict[str, SourceDocument] = {}
    for i, source in enumerate(dataset.sources):
        where = f"sources[{i}]"
        if source.edition_id in sources:
            problems.append((f"{where}.edition_id", "duplicate edition id"))
        if not source.edition_id.startswith(f"{source.document_id}@"):
            problems.append(
                (f"{where}.edition_id", "must start with the document id and '@'")
            )
        sources.setdefault(source.edition_id, source)

    ids: set[str] = set()
    texts: dict[str, str] = {}
    for i, query in enumerate(dataset.queries):
        where = _query_location(i, query)
        if query.query_id in ids:
            problems.append((f"{where}.query_id", "duplicate query id"))
        ids.add(query.query_id)
        key = normalized_query(query.query)
        if key in texts:
            problems.append(
                (
                    f"{where}.query",
                    f"same normalized text as query {texts[key]} "
                    "(case and whitespace are ignored)",
                )
            )
        texts.setdefault(key, query.query_id)
        problems += _query_problems(where, query, sources)
    return problems


def _query_problems(
    where: str, query: GoldenQuery, sources: Mapping[str, SourceDocument]
) -> list[Problem]:
    problems: list[Problem] = []
    if not query.essential:
        problems.append(
            (f"{where}.evidence", "needs at least one essential requirement")
        )
    requirement_ids: set[str] = set()
    spans: set[tuple[Any, ...]] = set()
    for r, requirement in enumerate(query.evidence):
        at = f"{where}.evidence[{r}] ({requirement.requirement_id})"
        if requirement.requirement_id in requirement_ids:
            problems.append((f"{at}.requirement_id", "duplicate requirement id"))
        requirement_ids.add(requirement.requirement_id)
        for a, span in enumerate(requirement.alternatives):
            span_at = f"{at}.alternatives[{a}]"
            key = _span_key(span)
            if key in spans:
                problems.append((span_at, "duplicate evidence span in this query"))
            spans.add(key)
            problems += _span_problems(span_at, span, sources.get(span.edition_id))
    problems += _review_problems(f"{where}.review", query.review)
    return problems


def _span_problems(
    where: str, span: EvidenceSpan, source: SourceDocument | None
) -> list[Problem]:
    if source is None:
        return [(f"{where}.edition_id", "is not one of the dataset's sources")]
    problems: list[Problem] = []
    for s, segment in enumerate(span.segments):
        at = f"{where}.segments[{s}]"
        if segment.page_number > source.total_pages:
            problems.append(
                (
                    f"{at}.page_number",
                    f"beyond the source's {source.total_pages} pages",
                )
            )
        if segment.end <= segment.start:
            problems.append((f"{at}.end", "must be greater than start"))
        elif len(segment.text) != segment.end - segment.start:
            problems.append(
                (
                    f"{at}.text",
                    f"has {len(segment.text)} characters, but end - start is "
                    f"{segment.end - segment.start}",
                )
            )
        if s and segment.page_number != span.segments[s - 1].page_number + 1:
            problems.append(
                (
                    f"{at}.page_number",
                    "segments of one span must be on consecutive pages, in order",
                )
            )
    return problems


def _review_problems(where: str, review: Review) -> list[Problem]:
    if review.status == "draft":
        if review.reviewed_by is not None or review.reviewed_on is not None:
            return [(where, "a draft has no reviewer and no review date")]
        return []
    problems: list[Problem] = []
    if review.reviewed_by is None or review.reviewed_on is None:
        problems.append((where, "a reviewed record needs reviewed_by and reviewed_on"))
    if review.reviewed_by == review.labeled_by:
        problems.append(
            (f"{where}.reviewed_by", "the reviewer must not be the labeler")
        )
    return problems


# ---------------------------------------------------------------------------
# Validation and loading
# ---------------------------------------------------------------------------


def validate_golden_dataset(data: object) -> GoldenDataset:
    """Validate parsed JSON (structure, then consistency) and return the model.

    Raises:
        GoldenDatasetError: Every problem found, in a deterministic order.
    """
    if not isinstance(data, Mapping):
        raise GoldenDatasetError(
            [("", f"expected a JSON object, got {type(data).__name__}")],
            consistency_checked=False,
        )
    problems = list(_surrogate_problems(data)) if _may_contain_surrogate(data) else []
    try:
        dataset = GoldenDataset.model_validate(data)
    except ValidationError as exc:
        problems += [
            (_location(item["loc"]), item["msg"])
            for item in exc.errors(include_url=False)
        ]
        raise GoldenDatasetError(problems, consistency_checked=False) from None
    problems += _dataset_problems(dataset)
    if problems:
        raise GoldenDatasetError(problems)
    return dataset


def load_golden_dataset(
    path: str | Path, *, limit: int = MAX_GOLDEN_BYTES
) -> tuple[GoldenDataset, str]:
    """Load and validate a golden dataset file; return it and its SHA-256.

    Raises:
        OSError: The file cannot be read.
        GoldenDatasetError: Too large, not UTF-8 JSON, duplicate JSON keys,
            or invalid.
    """
    try:
        raw = read_bounded_bytes(path, limit)
        data = parse_checkpoint_json(raw, Path(path).name)
    except InvalidExtractionFileError as exc:
        raise GoldenDatasetError(exc.problems, consistency_checked=False) from None
    return validate_golden_dataset(data), hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Source verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SourceText:
    """The identity and page text of one cleaned checkpoint."""

    sha256: str
    schema_version: str
    cleaning_rules_version: str
    document_id: str
    edition_id: str
    total_pages: int
    pdf_sha256: str | None
    pages: Mapping[int, tuple[str, str | None]]
    """Physical page number -> (cleaned Markdown, printed label or None)."""


def source_text_from_cleaned_file(path: str | Path) -> SourceText:
    """Read, hash and validate a cleaned checkpoint (the same bytes).

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: Not a valid cleaned checkpoint (2.2).
    """
    raw = read_bounded_bytes(path)
    data = parse_checkpoint_json(raw, Path(path).name)
    cleaned = CleanedDocument.from_dict(data)  # validates schema 2.2
    document = cleaned.document
    return SourceText(
        sha256=hashlib.sha256(raw).hexdigest(),
        schema_version=data["schema_version"],
        cleaning_rules_version=cleaned.rules_version,
        document_id=document.document_id,
        edition_id=document.edition_id,
        total_pages=document.total_pages,
        pdf_sha256=(
            document.source_fingerprint.sha256 if document.source_fingerprint else None
        ),
        pages={
            page.page_number: (
                page.markdown,
                page.printed_page.label if page.printed_page else None,
            )
            for page in cleaned.pages
        },
    )


def _identity_problems(
    where: str, source: SourceDocument, text: SourceText
) -> list[Problem]:
    basis = source.text_basis
    expected = (
        ("text_basis.sha256", basis.sha256, text.sha256),
        ("text_basis.schema_version", basis.schema_version, text.schema_version),
        (
            "text_basis.cleaning_rules_version",
            basis.cleaning_rules_version,
            text.cleaning_rules_version,
        ),
        ("document_id", source.document_id, text.document_id),
        ("total_pages", source.total_pages, text.total_pages),
        ("source_pdf_sha256", source.source_pdf_sha256, text.pdf_sha256),
    )
    return [
        (f"{where}.{field}", f"does not match the cleaned checkpoint ({actual})")
        for field, declared, actual in expected
        if declared != actual
    ]


def _segment_problems(
    where: str, span: EvidenceSpan, text: SourceText
) -> list[Problem]:
    problems: list[Problem] = []
    last = len(span.segments) - 1
    for s, segment in enumerate(span.segments):
        at = f"{where}.segments[{s}]"
        page = text.pages.get(segment.page_number)
        if page is None:
            problems.append((f"{at}.page_number", "page not in the cleaned checkpoint"))
            continue
        markdown, label = page
        if segment.end > len(markdown):
            problems.append(
                (f"{at}.end", f"beyond the page's {len(markdown)} characters")
            )
        elif markdown[segment.start : segment.end] != segment.text:
            problems.append(
                (f"{at}.text", "does not match the cleaned page text at [start:end)")
            )
        if segment.printed_page is not None and segment.printed_page != label:
            problems.append((f"{at}.printed_page", f"the page's label is {label!r}"))
        if s < last and segment.end != len(markdown):
            problems.append(
                (f"{at}.end", "a segment continued on the next page must end the page")
            )
        if s > 0 and segment.start != 0:
            problems.append(
                (f"{at}.start", "a continuation segment must start the page (0)")
            )
    return problems


def verify_evidence(dataset: GoldenDataset, texts: Sequence[SourceText]) -> None:
    """Check every evidence segment against the exact source text.

    Each segment is checked against **its own span's edition**: the dataset
    source with that ``edition_id`` and the supplied cleaned checkpoint whose
    own ``edition_id`` is the same. That checkpoint must have the declared
    SHA-256, schema and cleaning-rules versions, document, page count and PDF
    fingerprint. Every edition used by a span needs a checkpoint.

    This proves where the text is, not that it is relevant.

    Raises:
        GoldenDatasetError: Every mismatch found (locations only, no text).
    """
    problems: list[Problem] = []
    by_edition: dict[str, SourceText] = {}
    for i, text in enumerate(texts):
        if text.edition_id in by_edition:
            problems.append(
                (f"checkpoints[{i}]", f"second checkpoint for {text.edition_id}")
            )
        by_edition.setdefault(text.edition_id, text)

    declared = {s.edition_id: (i, s) for i, s in enumerate(dataset.sources)}
    for edition in by_edition:
        if edition not in declared:
            problems.append(
                ("checkpoints", f"{edition} is not one of the dataset's sources")
            )
    verified: set[str] = set()
    for edition, (i, source) in declared.items():
        if edition in by_edition:
            found = _identity_problems(f"sources[{i}]", source, by_edition[edition])
            problems += found
            if not found:
                verified.add(edition)

    missing: set[str] = set()
    for q, query in enumerate(dataset.queries):
        where = _query_location(q, query)
        for r, requirement in enumerate(query.evidence):
            at = f"{where}.evidence[{r}] ({requirement.requirement_id})"
            for a, span in enumerate(requirement.alternatives):
                span_at = f"{at}.alternatives[{a}]"
                if span.edition_id not in by_edition:
                    missing.add(span.edition_id)
                elif span.edition_id in verified:
                    problems += _segment_problems(
                        span_at, span, by_edition[span.edition_id]
                    )
    problems += [
        ("checkpoints", f"no cleaned checkpoint supplied for {edition}")
        for edition in sorted(missing)
    ]
    if problems:
        raise GoldenDatasetError(problems, heading="Golden evidence does not match")


def verify_against_cleaned_files(
    dataset: GoldenDataset, paths: Sequence[str | Path]
) -> None:
    """``verify_evidence`` with cleaned checkpoint files (one per edition).

    Raises:
        OSError, InvalidExtractionFileError: A checkpoint cannot be loaded.
        GoldenDatasetError: The evidence does not match.
    """
    verify_evidence(dataset, [source_text_from_cleaned_file(p) for p in paths])
