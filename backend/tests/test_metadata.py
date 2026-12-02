"""Unit tests for backend.ingestion.metadata (synthetic data, no layout model).

The synthetic publication mirrors the structure measured in ATP 7-22.02 (cover,
title page, roman front matter, N-M chapter labels, blank pages, back matter)
but uses invented values, so no sample-publication metadata is hardcoded.
"""

import hashlib
import json
import os
from pathlib import Path

import pytest
from conftest import layout_page, make_extraction

from backend.ingestion import (
    EnrichedDocument,
    ExtractionResult,
    MetadataOverrideError,
    ProtectedPathError,
    SourceMismatchError,
    enrich,
    save_enriched_json,
    save_extraction_json,
)
from backend.ingestion.__main__ import main
from backend.ingestion.metadata import (
    ENRICHED_SCHEMA_VERSION,
    PublicationDate,
    ensure_distinct_paths,
    extract_chapters,
    extract_document_metadata,
    extract_printed_pages,
    fingerprint_source,
    parse_override_args,
    parse_printed_label,
    parse_publication_date,
    parse_publication_number,
    roman_to_int,
    sha256_file,
    slugify_identifier,
    validate_overrides,
)

pytestmark = pytest.mark.unit

DATE = "1 March 2022"


def footer(*items: str) -> list[tuple[str, str]]:
    return [("page-footer", f"**{item}** \n\n") for item in items]


def cover(
    *,
    number: str = "FM 3-0",
    title: str = "OPERATIONS",
    month: str | None = "March 2022",
    publisher: str | None = "HEADQUARTERS, DEPARTMENT OF THE ARMY",
    title_class: str = "title",
    reverse: bool = False,
):
    parts = [
        ("page-header", f"**{number}** \n\n"),
        (title_class, f"## **{title}** \n\n"),
    ]
    if month:
        parts.append(("section-header", f"### **{month}** \n\n"))
    parts.append(
        ("text", "This publication supersedes FM 3-90, dated 1 January 2010. \n\n")
    )
    if publisher:
        parts.append(("section-header", f"## **{publisher}** \n\n"))
    return layout_page(0, *(reversed(parts) if reverse else parts))


def title_page(
    *,
    number: str = "FM 3-0",
    type_line: str | None = "Field Manual No. 3-0",
    date: str | None = DATE,
    label: str = "i",
):
    parts = []
    if type_line:
        parts.append(("page-header", f"{type_line} \n\n"))
    if date:
        parts.append(
            (
                "text",
                f"Headquarters Department of the Army Washington, DC, ({date}) \n\n",
            )
        )
    parts.append(("section-header", "# **OPERATIONS** \n\n"))
    return layout_page(0, *parts, *footer(DATE, number, label))


def body(label: str, *extra: tuple[str, str], number: str = "FM 3-0", date: str = DATE):
    # Footer order varies between left and right pages in real publications.
    order = (
        (date, label, number) if label.endswith(("2", "4")) else (date, number, label)
    )
    return layout_page(0, *extra, ("text", "Body text. \n\n"), *footer(*order))


def opening(chapter: int, title: str, label: str):
    return body(
        label,
        ("section-header", f"##### **Chapter {chapter}** \n\n"),
        ("section-header", f"### **{title}** \n\n"),
    )


def blank():
    return layout_page(0, ("page-footer", "This page intentionally left blank. \n\n"))


def publication(**cover_kwargs) -> ExtractionResult:
    """12 pages: cover, title, front, blank, ch1 (3 p), blank, ch2 (2 p), appx, gloss."""
    return make_extraction(
        [
            cover(**cover_kwargs),  # 1
            title_page(),  # 2  i
            body("ii"),  # 3  ii
            blank(),  # 4
            opening(1, "Foundations", "1-1"),  # 5
            body("1-2", ("page-header", "**Chapter 1** \n\n")),  # 6
            body("1-3", ("page-header", "**Foundations** \n\n")),  # 7
            blank(),  # 8
            opening(2, "Execution", "2-1"),  # 9
            body("2-2", ("page-header", "**Chapter 2** \n\n")),  # 10
            body("A-1", ("section-header", "## **Appendix A** \n\n")),  # 11
            body("Glossary-1"),  # 12
        ],
        filename="FM 3-0.pdf",
        metadata={"title": "fm3-0_final_WEB.pdf", "creationDate": "D:20230505"},
    )


@pytest.fixture
def enriched() -> EnrichedDocument:
    return enrich(publication())


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("i", ("roman", None, 1)),
        ("xiv", ("roman", None, 14)),
        ("XIX", ("roman", None, 19)),
        ("1-1", ("chapter", "1", 1)),
        ("3-13", ("chapter", "3", 13)),
        ("17-11", ("chapter", "17", 11)),
        ("A-2", ("appendix", "A", 2)),
        ("B-10", ("appendix", "B", 10)),
        ("Glossary-1", ("named", "Glossary", 1)),
        ("Source Notes-1", ("named", "Source Notes", 1)),
        ("17", ("arabic", None, 17)),
    ],
)
def test_parse_printed_label(text: str, expected: tuple) -> None:
    label = parse_printed_label(text)
    assert label is not None
    assert (label.kind, label.prefix, label.number) == expected
    assert label.label == text


@pytest.mark.parametrize(
    "text",
    [
        "",
        "iiii",
        "vv",
        "0",
        "1-0",
        "ATP 7-22.02",
        "1 October 2020",
        "Chapter 1",
        "This page intentionally left blank.",
    ],
)
def test_parse_printed_label_rejects_non_labels(text: str) -> None:
    assert parse_printed_label(text) is None


@pytest.mark.parametrize(
    ("numeral", "value"),
    [
        ("i", 1),
        ("iv", 4),
        ("ix", 9),
        ("xix", 19),
        ("xx", 20),
        ("XL", 40),
        ("mcmxc", 1990),
        ("iiii", None),
        ("vx", None),
        ("abc", None),
        ("", None),
    ],
)
def test_roman_to_int(numeral: str, value: int | None) -> None:
    assert roman_to_int(numeral) == value


@pytest.mark.parametrize(
    ("text", "value", "precision"),
    [
        ("1 October 2020", "2020-10-01", "day"),
        ("(01 October 2020)", "2020-10-01", "day"),
        ("Washington, DC, 15 June 2019", "2019-06-15", "day"),
        ("October 2020", "2020-10", "month"),
    ],
)
def test_parse_publication_date_preserves_precision(
    text: str, value: str, precision: str
) -> None:
    assert parse_publication_date(text) == PublicationDate(value, precision)


@pytest.mark.parametrize("text", ["31 February 2020", "no date here", "2020-10-01"])
def test_parse_publication_date_rejects_invalid(text: str) -> None:
    assert parse_publication_date(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ATP 7-22.02", ("ATP", "ATP 7-22.02")),
        ("see FM 3-0.", ("FM", "FM 3-0")),
        ("ADP 6-22", ("ADP", "ADP 6-22")),
        ("AR 350-1", ("AR", "AR 350-1")),
        ("TC 3-22.20", ("TC", "TC 3-22.20")),
        ("DA PAM 350-38", ("DA PAM", "DA PAM 350-38")),
        ("DA  PAM 600-8", ("DA PAM", "DA PAM 600-8")),
    ],
)
def test_parse_publication_number(text: str, expected: tuple[str, str]) -> None:
    assert parse_publication_number(text) == expected


def test_parse_publication_number_none() -> None:
    assert parse_publication_number("Holistic Health and Fitness") is None


def test_slugify_identifier() -> None:
    assert slugify_identifier("ATP 7-22.02") == "atp-7-22-02"
    assert slugify_identifier("DA PAM 350-38") == "da-pam-350-38"


@pytest.mark.parametrize(
    "size", [0, 10, 3 * 1024 * 1024 + 7], ids=["empty", "small", "multi-chunk"]
)
def test_sha256_file_matches_hashlib(tmp_path: Path, size: int) -> None:
    data = os.urandom(size)
    path = tmp_path / "file.bin"
    path.write_bytes(data)

    assert sha256_file(path) == hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Printed pages
# ---------------------------------------------------------------------------


def test_printed_labels_on_every_kind_of_page(enriched: EnrichedDocument) -> None:
    labels = [p.printed_page.label if p.printed_page else None for p in enriched.pages]

    assert labels == [
        None,
        "i",
        "ii",
        None,
        "1-1",
        "1-2",
        "1-3",
        None,
        "2-1",
        "2-2",
        "A-1",
        "Glossary-1",
    ]


def test_printed_label_provenance(enriched: EnrichedDocument) -> None:
    label = enriched.pages[5].printed_page  # "1-2", footer order differs here
    assert label.source == "page-footer"
    page = enriched.extraction.pages[5]
    box = next(b for b in page.page_boxes if b.index == label.box_index)
    assert "1-2" in page.box_text(box)  # box_index points at the label's own box


def test_header_is_used_when_footer_has_no_label() -> None:
    pages = [layout_page(0, ("page-header", "**iv** \n\n"), ("text", "x"))]

    labels, warnings = extract_printed_pages(make_extraction(pages).pages)

    assert labels[0].label == "iv" and labels[0].source == "page-header"
    assert warnings == []


def test_ambiguous_labels_are_left_unset_with_warning() -> None:
    pages = [layout_page(0, *footer("3", "4"))]

    labels, warnings = extract_printed_pages(make_extraction(pages).pages)

    assert labels == (None,)
    assert "ambiguous" in warnings[0]


def test_backwards_numbering_warns_but_is_not_corrected() -> None:
    pages = [layout_page(0, *footer(label)) for label in ("1-1", "1-3", "1-2")]

    labels, warnings = extract_printed_pages(make_extraction(pages).pages)

    assert [label.label for label in labels] == ["1-1", "1-3", "1-2"]
    assert len(warnings) == 1 and "'1-2' does not follow '1-3'" in warnings[0]


# ---------------------------------------------------------------------------
# Chapters
# ---------------------------------------------------------------------------


def test_chapter_assignment_and_transitions(enriched: EnrichedDocument) -> None:
    chapters = [
        (p.chapter.number, p.chapter.title) if p.chapter else None
        for p in enriched.pages
    ]

    assert chapters == [
        None,
        None,
        None,
        None,  # cover, front, blank
        (1, "Foundations"),
        (1, "Foundations"),
        (1, "Foundations"),
        None,  # blank between chapters
        (2, "Execution"),
        (2, "Execution"),
        None,
        None,  # appendix, glossary
    ]


def test_chapter_provenance_is_direct(enriched: EnrichedDocument) -> None:
    chapter = enriched.pages[6].chapter
    assert chapter.method == "printed-label"
    assert chapter.inferred is False
    assert chapter.title_page_number == 5


def test_label_without_opening_heading_has_unknown_title() -> None:
    pages = make_extraction([body("4-1"), body("4-2")]).pages
    labels, _ = extract_printed_pages(pages)

    chapters, warnings = extract_chapters(pages, labels)

    assert chapters[0].number == 4 and chapters[0].title is None
    assert any("no opening heading" in w for w in warnings)


def test_running_header_conflict_warns() -> None:
    pages = make_extraction(
        [
            opening(1, "Foundations", "1-1"),
            body("1-2", ("page-header", "**Chapter 3** \n\n")),
        ]
    ).pages
    labels, _ = extract_printed_pages(pages)

    _, warnings = extract_chapters(pages, labels)

    assert any(
        "running header 'Chapter 3' disagrees with chapter 1" in w for w in warnings
    )


def test_opening_heading_on_wrongly_labelled_page_is_ignored() -> None:
    pages = make_extraction([opening(2, "Execution", "1-9")]).pages
    labels, _ = extract_printed_pages(pages)

    chapters, warnings = extract_chapters(pages, labels)

    assert chapters[0].number == 1 and chapters[0].title is None  # not "Execution"
    assert any(
        "ignoring 'Chapter 2' heading on page 1 (labelled '1-9')" in w for w in warnings
    )


def test_sequential_fallback_without_chapter_labels() -> None:
    def arabic(label: str, *extra):
        return layout_page(0, *extra, ("text", "x \n\n"), *footer(label))

    pages = make_extraction(
        [
            arabic("iii"),
            arabic(
                "1",
                ("section-header", "Chapter 1 \n\n"),
                ("section-header", "Start \n\n"),
            ),
            arabic("2"),
            layout_page(0, ("text", "blank \n\n")),
            arabic(
                "3",
                ("section-header", "Chapter 2 \n\n"),
                ("section-header", "Next \n\n"),
            ),
            arabic("Index-1"),
        ]
    ).pages
    labels, _ = extract_printed_pages(pages)

    chapters, _ = extract_chapters(pages, labels)

    summary = [(c.number, c.method, c.inferred) if c else None for c in chapters]
    assert summary == [
        None,
        (1, "heading-sequence", True),
        (1, "heading-sequence", True),
        (1, "heading-sequence", True),  # carried forward: marked inferred
        (2, "heading-sequence", True),
        None,  # back matter ends the chapter
    ]


def test_duplicate_chapter_opening_keeps_first() -> None:
    pages = make_extraction(
        [opening(1, "Foundations", "1-1"), opening(1, "Again", "1-2")]
    ).pages
    labels, _ = extract_printed_pages(pages)

    chapters, warnings = extract_chapters(pages, labels)

    assert chapters[1].title == "Foundations"
    assert any("another opening heading" in w for w in warnings)


# ---------------------------------------------------------------------------
# Publication metadata
# ---------------------------------------------------------------------------


def test_document_metadata_from_printed_evidence(enriched: EnrichedDocument) -> None:
    doc = enriched.document

    assert doc.title == "OPERATIONS"
    assert doc.publication_number == "FM 3-0"  # not "FM 3-90" from body text
    assert doc.publication_type == "FM"
    assert doc.publication_type_name == "Field Manual"
    assert doc.publication_date == PublicationDate("2022-03-01", "day")
    assert doc.publisher == "HEADQUARTERS, DEPARTMENT OF THE ARMY"  # case kept
    assert doc.document_id == "fm-3-0"
    assert doc.edition_id == "fm-3-0@2022-03-01"
    assert doc.total_pages == 12 and doc.filename == "FM 3-0.pdf"


def test_document_provenance(enriched: EnrichedDocument) -> None:
    prov = enriched.document.provenance

    assert prov["title"].source == "layout:title" and prov["title"].page_number == 1
    assert prov["publication_date"].source == "title-page-block"
    assert prov["publication_date"].page_number == 2
    assert prov["publication_number"].source == "page-furniture-consensus"
    assert prov["publication_type_name"].source == "front-matter:page-header"
    assert prov["document_id"].source == "derived:publication_number"


def test_embedded_metadata_is_never_used(enriched: EnrichedDocument) -> None:
    assert enriched.document.title != "fm3-0_final_WEB.pdf"
    assert enriched.document.publication_date.value.startswith("2022-03")
    assert enriched.extraction.metadata["title"] == "fm3-0_final_WEB.pdf"


def test_reordered_cover_boxes_give_same_result(enriched: EnrichedDocument) -> None:
    reordered = enrich(publication(reverse=True)).document

    assert reordered.title == enriched.document.title
    assert reordered.publisher == enriched.document.publisher
    assert reordered.publication_date == enriched.document.publication_date


def test_type_name_falls_back_to_code_map() -> None:
    pages = list(publication().pages)
    pages[1] = title_page(type_line=None)

    doc = enrich(make_extraction(pages)).document

    assert doc.publication_type_name == "Field Manual"
    assert doc.provenance["publication_type_name"].source == "code-map"


def test_month_precision_when_only_month_is_known() -> None:
    # Cover says "March 2022"; no title-page block and no footer dates.
    pages = [cover()] + [
        layout_page(0, ("text", "x"), *footer("FM 3-0", label))
        for label in ("1-1", "1-2")
    ]

    doc = enrich(make_extraction(pages)).document

    assert doc.publication_date == PublicationDate("2022-03", "month")
    assert doc.edition_id == "fm-3-0@2022-03"


def test_exact_date_conflicting_with_cover_month_falls_back_to_month() -> None:
    pages = list(publication(month="April 2022").pages)

    doc = enrich(make_extraction(pages)).document

    assert doc.publication_date == PublicationDate("2022-04", "month")
    assert any("conflicts with 2022-04 on the cover" in w for w in doc.warnings)


def test_title_page_date_wins_over_footer_consensus() -> None:
    pages = list(publication().pages)
    pages[1] = title_page(date="2 March 2022")

    doc = enrich(make_extraction(pages)).document

    assert doc.publication_date.value == "2022-03-02"
    assert any("footers say 2022-03-01" in w for w in doc.warnings)


def test_footer_consensus_when_no_title_page_date() -> None:
    pages = list(publication().pages)
    pages[1] = title_page(date=None)

    doc = enrich(make_extraction(pages)).document

    assert doc.publication_date == PublicationDate("2022-03-01", "day")
    assert doc.provenance["publication_date"].source == "page-footer-consensus"


def test_title_fallback_and_missing_values() -> None:
    fallback = enrich(
        make_extraction(list(publication(title_class="section-header").pages))
    )
    assert fallback.document.title == "OPERATIONS"
    assert (
        fallback.document.provenance["title"].source == "layout:section-header-fallback"
    )
    assert any("no 'title' layout box" in w for w in fallback.document.warnings)

    empty = enrich(
        make_extraction(
            [layout_page(0, ("text", "nothing here"))], filename="Some Doc.pdf"
        )
    )
    doc = empty.document
    assert (
        doc.title,
        doc.publication_number,
        doc.publication_type,
        doc.publication_type_name,
        doc.publication_date,
        doc.publisher,
    ) == (None,) * 6
    assert doc.document_id == "some-doc"
    assert doc.provenance["document_id"].source == "filename"
    assert doc.edition_id == "some-doc@unknown"
    assert empty.pages[0].printed_page is None and empty.pages[0].chapter is None


def test_multiple_title_boxes_warn() -> None:
    pages = list(publication().pages)
    pages[2] = layout_page(0, ("title", "## **OTHER TITLE** \n\n"), *footer("ii"))

    doc = enrich(make_extraction(pages)).document

    assert doc.title == "OPERATIONS"
    assert any("different title boxes" in w for w in doc.warnings)


def test_competing_publication_numbers_warn() -> None:
    pages = list(publication().pages) + [
        body(f"2-{n}", number="FM 3-90") for n in (3, 4, 5)
    ]

    doc = enrich(make_extraction(pages)).document

    assert doc.publication_number == "FM 3-0"
    assert any("competes with 'FM 3-90'" in w for w in doc.warnings)


def test_identifiers_are_deterministic() -> None:
    first, second = enrich(publication()), enrich(publication())

    assert first.document == second.document
    assert first.to_dict() == second.to_dict()


# ---------------------------------------------------------------------------
# Overrides (REV-003)
# ---------------------------------------------------------------------------


def test_publication_number_override_updates_dependent_fields() -> None:
    doc = enrich(publication(), overrides={"publication_number": "ATP 3-21.8"}).document

    assert doc.publication_number == "ATP 3-21.8"
    assert doc.publication_type == "ATP"
    assert (
        doc.publication_type_name == "Army Techniques Publication"
    )  # not "Field Manual"
    assert doc.provenance["publication_type_name"].source == "code-map"
    assert doc.document_id == "atp-3-21-8"
    assert doc.edition_id == "atp-3-21-8@2022-03-01"
    assert doc.provenance["publication_number"].source == "override"
    assert any("replaces printed evidence 'FM 3-0'" in w for w in doc.warnings)


def test_publication_date_override_updates_edition_id() -> None:
    doc = enrich(publication(), overrides={"publication_date": "June 2023"}).document

    assert doc.publication_date == PublicationDate("2023-06", "month")
    assert doc.edition_id == "fm-3-0@2023-06"


def test_consistent_type_name_override_is_accepted() -> None:
    doc = enrich(
        publication(), overrides={"publication_type_name": "field manual"}
    ).document
    assert doc.publication_type_name == "field manual"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"publication_type_name": "Army Regulation"},
            "contradicts publication type 'FM'",
        ),
        ({"document_id": "x"}, "derived field 'document_id'"),
        ({"publication_type": "AR"}, "override publication_number instead"),
        ({"sha256": "abc"}, "computed from the PDF"),
        ({"colour": "red"}, "unknown override field 'colour'"),
        ({"title": "   "}, "is empty"),
        ({"publication_number": "Operations 3"}, "not a recognized publication number"),
        ({"publication_date": "2020-10-01"}, "must be like '1 October 2020'"),
        ({"publication_date": "31 February 2020"}, "must be like"),
        ({"source_url": "armypubs.army.mil/doc.pdf"}, "absolute http(s) URL"),
        ({"source_url": "ftp://example.mil/x.pdf"}, "absolute http(s) URL"),
    ],
)
def test_invalid_overrides_are_rejected(overrides: dict, message: str) -> None:
    with pytest.raises(
        MetadataOverrideError, match=message.replace("(", r"\(").replace(")", r"\)")
    ):
        enrich(publication(), overrides=overrides)


def test_override_args_parsing() -> None:
    assert parse_override_args(["title=A = B", "publisher=HQ"]) == {
        "title": "A = B",
        "publisher": "HQ",
    }
    with pytest.raises(MetadataOverrideError, match="FIELD=VALUE"):
        parse_override_args(["title"])
    with pytest.raises(MetadataOverrideError, match="more than once"):
        parse_override_args(["title=a", "title=b"])


def test_source_url_given_twice_is_rejected() -> None:
    with pytest.raises(MetadataOverrideError, match="source_url given twice"):
        enrich(
            publication(),
            source_url="https://a.mil/x.pdf",
            overrides={"source_url": "https://b.mil/x.pdf"},
        )


def test_source_url_is_recorded_with_provenance() -> None:
    doc = enrich(publication(), source_url="https://example.mil/fm3-0.pdf").document

    assert doc.source_url == "https://example.mil/fm3-0.pdf"
    assert doc.provenance["source_url"].source == "override"


def test_validate_overrides_returns_parsed_values() -> None:
    parsed = validate_overrides(
        {"publication_number": "DA  PAM 350-38", "publication_date": "1 May 2021"}
    )
    assert parsed == {
        "publication_number": "DA PAM 350-38",
        "publication_date": PublicationDate("2021-05-01", "day"),
    }


# ---------------------------------------------------------------------------
# Source fingerprint (REV-001)
# ---------------------------------------------------------------------------


def test_no_pdf_means_no_fingerprint(enriched: EnrichedDocument) -> None:
    assert enriched.document.source_fingerprint is None
    assert any("no PDF supplied" in w for w in enriched.document.warnings)


def test_supplied_pdf_is_hashed_but_unverified(
    synthetic_pdf: Path, synthetic_result: ExtractionResult
) -> None:
    warnings: list[str] = []
    fp = fingerprint_source(synthetic_result, synthetic_pdf, warnings=warnings)

    assert fp.sha256 == hashlib.sha256(synthetic_pdf.read_bytes()).hexdigest()
    assert (fp.verified, fp.basis) == (False, "supplied-pdf")
    assert any("NOT verified" in w for w in warnings)


def test_same_run_integrity_check_is_not_verification(
    synthetic_pdf: Path, synthetic_result: ExtractionResult
) -> None:
    before = hashlib.sha256(synthetic_pdf.read_bytes()).hexdigest()
    warnings: list[str] = []

    fp = fingerprint_source(
        synthetic_result, synthetic_pdf, pre_extraction_sha256=before, warnings=warnings
    )

    assert (fp.verified, fp.basis) == (False, "same-run")
    assert any(
        "same-run integrity check" in w and "NOT verified" in w for w in warnings
    )


def test_recorded_fingerprint_verifies_or_rejects(
    synthetic_pdf: Path, synthetic_result: ExtractionResult
) -> None:
    good = hashlib.sha256(synthetic_pdf.read_bytes()).hexdigest()

    fp = fingerprint_source(synthetic_result, synthetic_pdf, recorded_sha256=good)
    assert (fp.verified, fp.basis) == (True, "extraction-record")

    with pytest.raises(SourceMismatchError, match="does not match"):
        fingerprint_source(synthetic_result, synthetic_pdf, recorded_sha256="0" * 64)

    unchecked = fingerprint_source(synthetic_result, None, recorded_sha256=good)
    assert (unchecked.verified, unchecked.basis) == (False, "extraction-record")


def test_page_count_mismatch_is_rejected(make_pdf, synthetic_result) -> None:
    other = make_pdf(["one page only"], filename="synthetic.pdf")
    with pytest.raises(
        SourceMismatchError, match="has 1 pages but the extraction has 3"
    ):
        fingerprint_source(synthetic_result, other)


def test_unopenable_pdf_is_rejected(tmp_path: Path, synthetic_result) -> None:
    bad = tmp_path / "synthetic.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(SourceMismatchError, match="cannot open"):
        fingerprint_source(synthetic_result, bad)


def test_filename_mismatch_only_warns(
    tmp_path: Path, synthetic_pdf, synthetic_result
) -> None:
    renamed = tmp_path / "renamed.pdf"
    renamed.write_bytes(synthetic_pdf.read_bytes())
    warnings: list[str] = []

    fingerprint_source(synthetic_result, renamed, warnings=warnings)

    assert any("differs from the extraction's filename" in w for w in warnings)


def test_edition_id_falls_back_to_fingerprint(synthetic_pdf, synthetic_result) -> None:
    doc = enrich(synthetic_result, synthetic_pdf).document  # synthetic has no date
    sha = hashlib.sha256(synthetic_pdf.read_bytes()).hexdigest()
    assert doc.edition_id == f"{doc.document_id}@sha256:{sha[:12]}"


# ---------------------------------------------------------------------------
# Serialization and backward compatibility (REV-004)
# ---------------------------------------------------------------------------

V20_KEYS = {
    "schema_version",
    "filename",
    "total_pages",
    "extractor",
    "metadata",
    "pages",
}
V20_PAGE_KEYS = {"page_number", "markdown", "toc_items", "page_boxes"}


def test_enriched_dict_structure(enriched: EnrichedDocument) -> None:
    data = json.loads(json.dumps(enriched.to_dict()))

    assert data["schema_version"] == ENRICHED_SCHEMA_VERSION == "2.1"
    assert set(data) == V20_KEYS | {"document"}
    assert set(data["document"]["source_fingerprint"] or {}) <= {
        "sha256",
        "verified",
        "basis",
    }
    assert data["document"]["publication_date"] == {
        "value": "2022-03-01",
        "precision": "day",
    }
    for page in data["pages"]:
        assert set(page) == V20_PAGE_KEYS | {"printed_page", "chapter"}
    assert data["pages"][5]["printed_page"]["source"] == "page-footer"
    assert data["pages"][5]["chapter"]["method"] == "printed-label"
    assert data["pages"][0]["printed_page"] is None


def test_removing_enrichment_keys_restores_the_v20_dict(
    enriched: EnrichedDocument,
) -> None:
    original = enriched.extraction.to_dict()
    data = enriched.to_dict()

    data.pop("document")
    for page in data["pages"]:
        page.pop("printed_page")
        page.pop("chapter")
    data["schema_version"] = "2.0"

    assert data == original  # no v2.0 value was altered, Markdown included


def test_enriched_file_loads_back_as_the_same_extraction(
    enriched: EnrichedDocument,
) -> None:
    assert ExtractionResult.from_dict(enriched.to_dict()) == enriched.extraction


def test_tolerant_v20_consumer_reads_v21(enriched: EnrichedDocument) -> None:
    def v20_consumer(data: dict) -> list[tuple[int, str]]:
        # Reads only the keys it knows; ignores anything else.
        return [(p["page_number"], p["markdown"]) for p in data["pages"]]

    assert v20_consumer(enriched.to_dict()) == v20_consumer(
        enriched.extraction.to_dict()
    )


def test_strict_v20_version_check_rejects_v21_by_design(
    enriched: EnrichedDocument,
) -> None:
    # Documented as unsupported: a consumer pinned to "2.0" will refuse 2.1.
    def strict_consumer(data: dict) -> None:
        if data["schema_version"] != "2.0":
            raise ValueError("unsupported")

    strict_consumer(enriched.extraction.to_dict())
    with pytest.raises(ValueError):
        strict_consumer(enriched.to_dict())


def test_enrichment_does_not_change_the_extraction() -> None:
    result = publication()
    before = json.dumps(result.to_dict())

    enriched = enrich(result)

    assert enriched.extraction is result
    assert json.dumps(result.to_dict()) == before


# ---------------------------------------------------------------------------
# Protected paths (REV-005)
# ---------------------------------------------------------------------------


def test_ensure_distinct_paths(tmp_path: Path) -> None:
    source = tmp_path / "data" / "x.json"
    source.parent.mkdir()
    source.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(source)
    hard = tmp_path / "hard.json"
    os.link(source, hard)

    for alias in (source, tmp_path / "data" / ".." / "data" / "x.json", link, hard):
        with pytest.raises(ProtectedPathError):
            ensure_distinct_paths(alias, [source])
    ensure_distinct_paths(tmp_path / "other.json", [source, None])


def test_save_enriched_json_refuses_protected_path(
    enriched: EnrichedDocument, tmp_path: Path
) -> None:
    source = tmp_path / "in.json"
    source.write_text("original")

    with pytest.raises(ProtectedPathError):
        save_enriched_json(enriched, source, protected=[source])
    assert source.read_text() == "original"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@pytest.fixture
def extraction_file(tmp_path: Path, synthetic_result: ExtractionResult) -> Path:
    return save_extraction_json(synthetic_result, tmp_path / "synthetic.json")


def test_cli_enrich_writes_file_and_leaves_input_untouched(
    extraction_file: Path, synthetic_pdf: Path, tmp_path: Path
) -> None:
    before = sha256_file(extraction_file)
    output = tmp_path / "out" / "synthetic.enriched.json"

    code = main(
        [
            "enrich",
            str(extraction_file),
            "--pdf",
            str(synthetic_pdf),
            "-o",
            str(output),
            "--source-url",
            "https://example.mil/s.pdf",
        ]
    )

    assert code == 0
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["schema_version"] == "2.1"
    assert data["document"]["source_fingerprint"]["basis"] == "supplied-pdf"
    assert data["document"]["source_url"] == "https://example.mil/s.pdf"
    assert sha256_file(extraction_file) == before


def test_cli_enrich_without_pdf(extraction_file: Path, tmp_path: Path) -> None:
    output = tmp_path / "e.json"
    assert main(["enrich", str(extraction_file), "-o", str(output)]) == 0
    assert json.loads(output.read_text())["document"]["source_fingerprint"] is None


@pytest.mark.parametrize(
    "case",
    ["overwrite-input", "bad-json", "wrong-pdf", "bad-override", "pdf-as-output"],
)
def test_cli_enrich_failures_return_one(
    case: str, extraction_file: Path, tmp_path: Path, make_pdf
) -> None:
    before = sha256_file(extraction_file)
    args = ["enrich", str(extraction_file), "-o", str(tmp_path / "e.json")]
    if case == "overwrite-input":
        args = ["enrich", str(extraction_file), "-o", str(extraction_file)]
    elif case == "bad-json":
        bad = tmp_path / "bad.json"
        bad.write_text("{nope")
        args[1] = str(bad)
    elif case == "wrong-pdf":
        args += ["--pdf", str(make_pdf(["only one page"]))]
    elif case == "bad-override":
        args += ["--override", "document_id=x"]
    elif case == "pdf-as-output":
        pdf = make_pdf(["a", "b", "c"])
        args = ["enrich", str(extraction_file), "--pdf", str(pdf), "-o", str(pdf)]

    assert main(args) == 1
    assert sha256_file(extraction_file) == before


def test_cli_extract_with_enrich_writes_both_files(make_pdf, tmp_path: Path) -> None:
    pdf = make_pdf(["<h1>Chapter 1</h1>", "Body"], filename="doc.pdf")
    output = tmp_path / "doc.json"

    assert main([str(pdf), "-o", str(output), "--enrich"]) == 0

    enriched = json.loads((tmp_path / "doc.enriched.json").read_text())
    assert json.loads(output.read_text())["schema_version"] == "2.0"
    assert enriched["schema_version"] == "2.1"
    assert enriched["document"]["source_fingerprint"]["basis"] == "same-run"
    assert enriched["document"]["source_fingerprint"]["verified"] is False


def test_cli_extract_validates_before_slow_extraction(
    make_pdf, tmp_path, monkeypatch
) -> None:
    import backend.ingestion.__main__ as cli

    pdf = make_pdf(["x"])
    monkeypatch.setattr(cli, "extract_pdf", lambda *a: pytest.fail("extraction ran"))

    assert (
        main(
            [
                str(pdf),
                "-o",
                str(tmp_path / "o.json"),
                "--enrich",
                "--override",
                "colour=red",
            ]
        )
        == 1
    )
    assert main([str(pdf), "-o", str(pdf)]) == 1  # output would overwrite the PDF


def test_cli_metadata_options_require_enrich(make_pdf, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        main(
            [
                str(make_pdf(["x"])),
                "-o",
                str(tmp_path / "o.json"),
                "--source-url",
                "https://example.mil",
            ]
        )
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# Remaining fallback and failure paths
# ---------------------------------------------------------------------------


def test_chapter_opening_without_title_warns() -> None:
    pages = make_extraction(
        [body("1-1", ("section-header", "##### **Chapter 1** \n\n"))]
    ).pages
    labels, _ = extract_printed_pages(pages)

    chapters, warnings = extract_chapters(pages, labels)

    assert chapters[0].number == 1 and chapters[0].title is None
    assert chapters[0].title_page_number is None  # no title, so no title source
    assert any("no title heading after 'Chapter 1'" in w for w in warnings)


def test_publication_number_from_front_matter_when_no_furniture() -> None:
    pages = [layout_page(0, ("title", "## **FM 3-0 OPERATIONS** \n\n"))]

    doc = enrich(make_extraction(pages)).document

    assert doc.publication_number == "FM 3-0"
    assert doc.provenance["publication_number"].source == "front-matter:title"


def test_footer_dates_below_majority_are_ignored() -> None:
    pages = [layout_page(0, ("text", "x"), *footer("1-1", "5 May 2020"))] + [
        layout_page(0, ("text", "x"), *footer(f"1-{n}")) for n in (2, 3, 4)
    ]

    doc = enrich(make_extraction(pages)).document

    assert doc.publication_date is None  # 1 of 4 labelled pages is not consensus
    assert any("publication date: not found" in w for w in doc.warnings)


def test_cli_enrich_unwritable_output_returns_one(
    extraction_file: Path, tmp_path: Path
) -> None:
    directory = tmp_path / "is-a-directory"
    directory.mkdir()

    assert main(["enrich", str(extraction_file), "-o", str(directory)]) == 1


def test_cli_extract_enrich_failures_return_one(
    make_pdf, tmp_path: Path, monkeypatch
) -> None:
    import backend.ingestion.__main__ as cli

    pdf = make_pdf(["x"], filename="doc.pdf")
    output = tmp_path / "doc.json"

    def mismatch(*args, **kwargs):
        raise SourceMismatchError("simulated")

    monkeypatch.setattr(cli, "enrich", mismatch)
    assert main([str(pdf), "-o", str(output), "--enrich"]) == 1
    assert output.exists()  # the extraction checkpoint is still written

    monkeypatch.undo()
    (tmp_path / "doc.enriched.json").mkdir()  # enriched path is unwritable
    assert main([str(pdf), "-o", str(output), "--enrich"]) == 1


# ---------------------------------------------------------------------------
# Regression tests for the AFT-004 code review findings
# ---------------------------------------------------------------------------


def chapter_page(label: str, *headers: str):
    return body(label, *[("page-header", f"**{h}** \n\n") for h in headers])


def chapters_of(pages_list):
    pages = make_extraction(pages_list).pages
    labels, _ = extract_printed_pages(pages)
    return extract_chapters(pages, labels)


def test_h1_opening_title_conflicting_with_running_headers_is_unresolved() -> None:
    chapters, warnings = chapters_of(
        [
            opening(1, "DRILL AND CEREMONY", "1-1"),  # real title heading missing
            chapter_page("1-2", "Chapter 1"),
            chapter_page("1-3", "Physical Training Drills"),
            chapter_page("1-4", "Chapter 1"),
            chapter_page("1-5", "Physical Training Drills"),
        ]
    )

    assert {c.title for c in chapters} == {None}
    assert all(c.title_page_number is None for c in chapters)
    assert any(
        "opening heading 'DRILL AND CEREMONY' disagrees with running header "
        "'Physical Training Drills'; title left unresolved" in w
        for w in warnings
    )


def test_h1_agreeing_running_headers_keep_the_title() -> None:
    chapters, warnings = chapters_of(
        [
            opening(1, "Physical Training Drills", "1-1"),
            chapter_page("1-2", "Chapter 1"),
            chapter_page("1-3", "PHYSICAL TRAINING  DRILLS"),  # case/space differ
            chapter_page("1-5", "PHYSICAL TRAINING  DRILLS"),
        ]
    )

    assert {c.title for c in chapters} == {"Physical Training Drills"}
    assert warnings == []


def test_h1_varying_section_headers_are_not_title_evidence() -> None:
    # Running headers that change page to page are section names, not titles.
    chapters, warnings = chapters_of(
        [
            opening(1, "Foundations", "1-1"),
            chapter_page("1-2", "Command Types"),
            chapter_page("1-3", "Command Delivery"),
            chapter_page("1-4", "Formations"),
        ]
    )

    assert {c.title for c in chapters} == {"Foundations"}
    assert warnings == []


def test_h1_single_occurrence_header_is_not_title_evidence() -> None:
    chapters, warnings = chapters_of(
        [opening(1, "Foundations", "1-1"), chapter_page("1-2", "Something Else")]
    )

    assert chapters[1].title == "Foundations"
    assert warnings == []


def test_m1_contents_heading_does_not_become_the_opening() -> None:
    contents = layout_page(
        0,
        ("section-header", "Chapter 1 \n\n"),
        ("section-header", "FOUNDATIONS ........ 1-1 \n\n"),
        *footer("iii"),
    )
    chapters, warnings = chapters_of(
        [contents, opening(1, "Foundations", "1-1"), body("1-2")]
    )

    assert chapters[0] is None
    assert chapters[1].title == "Foundations"
    assert chapters[1].title_page_number == 2  # the real opening, not the Contents
    assert any(
        "ignoring 'Chapter 1' heading on page 1 (labelled 'iii')" in w for w in warnings
    )


def test_m1_sequential_fallback_ignores_front_matter_headings() -> None:
    def arabic(label, *extra):
        return layout_page(0, *extra, ("text", "x \n\n"), *footer(label))

    contents = arabic(
        "ii",
        ("section-header", "Chapter 1 \n\n"),
        ("section-header", "Start .... 1 \n\n"),
    )
    chapters, warnings = chapters_of(
        [
            contents,
            arabic(
                "1",
                ("section-header", "Chapter 1 \n\n"),
                ("section-header", "Start \n\n"),
            ),
            arabic("2"),
        ]
    )

    assert chapters[0] is None  # front matter is not pulled into chapter 1
    assert [(c.number, c.title, c.method) for c in chapters[1:]] == [
        (1, "Start", "heading-sequence"),
        (1, "Start", "heading-sequence"),
    ]
    assert any("labelled 'ii'" in w for w in warnings)


def test_m2_contradictory_printed_type_name_uses_code_map() -> None:
    pages = list(publication().pages)
    pages[1] = title_page(type_line="Army Regulation No. 3-0")

    doc = enrich(make_extraction(pages)).document

    assert doc.publication_type == "FM"
    assert doc.publication_type_name == "Field Manual"
    assert doc.provenance["publication_type_name"].source == "code-map"
    assert any(
        "printed 'Army Regulation'" in w and "contradicts type 'FM'" in w
        for w in doc.warnings
    )


def test_m2_type_name_must_start_the_box() -> None:
    pages = list(publication().pages)
    pages[1] = title_page(type_line="Headquarters Washington Field Manual No. 3-0")

    doc = enrich(make_extraction(pages)).document

    # The printed line is not used (a greedy match would have produced
    # "Headquarters Washington Field Manual"); the code map supplies the name.
    assert doc.publication_type_name == "Field Manual"
    assert doc.provenance["publication_type_name"].source == "code-map"


def test_m3_cover_with_arabic_page_number_keeps_cover_metadata() -> None:
    pages = [
        layout_page(
            0,
            ("title", "## **OPERATIONS** \n\n"),
            ("section-header", "## **HEADQUARTERS, DEPARTMENT OF THE ARMY** \n\n"),
            *footer("FM 3-0", "1"),
        ),
        layout_page(0, ("text", "x"), *footer("FM 3-0", "2")),
    ]

    doc = enrich(make_extraction(pages)).document

    assert doc.title == "OPERATIONS"
    assert doc.publisher == "HEADQUARTERS, DEPARTMENT OF THE ARMY"


def test_l1_cli_rejects_duplicate_source_url_before_extraction(
    make_pdf, tmp_path: Path, monkeypatch
) -> None:
    import backend.ingestion.__main__ as cli

    monkeypatch.setattr(cli, "extract_pdf", lambda *a: pytest.fail("extraction ran"))
    code = main(
        [
            str(make_pdf(["x"])),
            "-o",
            str(tmp_path / "o.json"),
            "--enrich",
            "--source-url",
            "https://a.mil/x.pdf",
            "--override",
            "source_url=https://b.mil/x.pdf",
        ]
    )

    assert code == 1
    assert not (tmp_path / "o.json").exists()


def test_l2_footer_dates_count_once_per_page() -> None:
    pages = [layout_page(0, ("text", "x"), *footer("1-1", "5 May 2020", "5 May 2020"))]
    pages += [layout_page(0, ("text", "x"), *footer(f"1-{n}")) for n in (2, 3, 4)]

    doc = enrich(make_extraction(pages)).document

    assert doc.publication_date is None  # 1 of 4 pages, however many boxes


def test_l3_dates_quoted_in_body_text_are_not_the_publication_date() -> None:
    pages = list(publication().pages)
    pages[1] = layout_page(
        0,
        ("text", "Headquarters guidance in FM 3-90, dated 2 March 2022, applies. \n\n"),
        *footer(DATE, "FM 3-0", "i"),
    )

    doc = enrich(make_extraction(pages)).document

    assert doc.publication_date.value == "2022-03-01"  # footer consensus, not 2 March
    assert doc.provenance["publication_date"].source == "page-footer-consensus"


def test_l4_pdf_changed_during_run_is_rejected(
    synthetic_pdf: Path, synthetic_result: ExtractionResult
) -> None:
    with pytest.raises(SourceMismatchError, match="changed during the run"):
        fingerprint_source(
            synthetic_result, synthetic_pdf, pre_extraction_sha256="a" * 64
        )


def test_l4_cli_same_run_check_detects_modified_pdf(
    make_pdf, tmp_path: Path, monkeypatch
) -> None:
    import backend.ingestion.__main__ as cli

    pdf = make_pdf(["one", "two"], filename="doc.pdf")
    real_extract = cli.extract_pdf

    def extract_then_modify(path):
        result = real_extract(path)
        with pdf.open("ab") as file:  # simulate the file changing mid-run
            file.write(b"\n% appended")
        return result

    monkeypatch.setattr(cli, "extract_pdf", extract_then_modify)

    assert main([str(pdf), "-o", str(tmp_path / "doc.json"), "--enrich"]) == 1
    assert not (tmp_path / "doc.enriched.json").exists()


def test_l5_recorded_fingerprint_is_normalized_and_validated(
    synthetic_pdf: Path, synthetic_result: ExtractionResult
) -> None:
    digest = hashlib.sha256(synthetic_pdf.read_bytes()).hexdigest()

    fp = fingerprint_source(
        synthetic_result, synthetic_pdf, recorded_sha256=f"  {digest.upper()}\n"
    )
    assert (fp.verified, fp.sha256) == (True, digest)

    for bad in ("not-a-hash", digest[:-1], digest + "0"):
        with pytest.raises(ValueError, match="not a SHA-256 hex digest"):
            fingerprint_source(synthetic_result, synthetic_pdf, recorded_sha256=bad)


def test_l7_invalid_date_does_not_stop_the_search() -> None:
    assert parse_publication_date("31 February 2020, revised 1 March 2020") == (
        PublicationDate("2020-03-01", "day")
    )
    # An invalid exact date is never demoted to its month.
    assert parse_publication_date("31 February 2020") is None
    assert parse_publication_date("31 February 2020 or March 2021") == (
        PublicationDate("2021-03", "month")
    )


def test_l8_overrides_are_validated_once_per_enrich(monkeypatch) -> None:
    import backend.ingestion.metadata as metadata

    calls = []
    real = metadata.validate_overrides

    def spy(overrides):
        calls.append(dict(overrides))
        return real(overrides)

    monkeypatch.setattr(metadata, "validate_overrides", spy)
    enrich(publication(), overrides={"title": "X"})

    assert len(calls) == 1


def test_l8_public_extract_document_metadata_still_validates() -> None:
    result = publication()
    labels, _ = extract_printed_pages(result.pages)

    with pytest.raises(MetadataOverrideError, match="derived field"):
        extract_document_metadata(result, labels, overrides={"document_id": "x"})


def test_l9_single_enriched_schema_version() -> None:
    import backend.ingestion.metadata as metadata
    import backend.ingestion.pdf_extractor as extractor

    assert metadata.ENRICHED_SCHEMA_VERSION is extractor.ENRICHED_SCHEMA_VERSION
    assert extractor.ENRICHED_SCHEMA_VERSION in extractor.READABLE_SCHEMA_VERSIONS
