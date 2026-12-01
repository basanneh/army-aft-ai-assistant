"""Integration tests: metadata enrichment of a real publication (opt-in).

    AFT_SAMPLE_PDF="../data/raw/ATP 7-22.02.pdf" uv run pytest -m integration

Uses the session-scoped extraction from conftest.py (extracted once).

The expected values for ATP 7-22.02 below were read from the extracted output
during AFT-004 planning. The reference pages still require visual verification
against the PDF before the story is accepted; passing these tests does not
prove that every page's metadata is correct.
"""

import hashlib
from collections import Counter
from pathlib import Path

import pytest

from backend.ingestion import EnrichedDocument, ExtractionResult, enrich

pytestmark = [pytest.mark.integration, pytest.mark.slow]

# Verified-against-extraction facts for specific publications.
KNOWN_PUBLICATIONS = {
    "ATP 7-22.02.pdf": {
        "document": {
            "document_id": "atp-7-22-02",
            "edition_id": "atp-7-22-02@2020-10-01",
            "title": "HOLISTIC HEALTH AND FITNESS DRILLS AND EXERCISES",
            "publication_number": "ATP 7-22.02",
            "publication_type": "ATP",
            "publication_type_name": "Army Techniques Publication",
            "publisher": "HEADQUARTERS, DEPARTMENT OF THE ARMY",
        },
        "publication_date": ("2020-10-01", "day"),
        "label_kinds": {"chapter": 219, "roman": 17, "named": 9, None: 19},
        "chapters": 17,
        # physical page: (printed label, chapter number, chapter title)
        "reference_pages": {
            1: (None, None, None),
            3: ("i", None, None),
            16: (None, None, None),
            22: ("xx", None, None),
            23: ("1-1", 1, "Physical Training Drills"),
            32: (None, None, None),
            33: ("2-1", 2, "Positions and Grips"),
            76: ("5-12", 5, "Conditioning Drills"),
            237: ("17-1", 17, "Preventive Maintenance Checks and Services Drills"),
            249: ("Source Notes-1", None, None),
            257: ("Index-1", None, None),
            261: (None, None, None),
        },
    },
}


@pytest.fixture(scope="module")
def enriched(sample_extraction: ExtractionResult, sample_pdf: Path) -> EnrichedDocument:
    return enrich(sample_extraction, sample_pdf)


@pytest.fixture(scope="module")
def known(sample_pdf: Path) -> dict:
    facts = KNOWN_PUBLICATIONS.get(sample_pdf.name)
    if facts is None:
        pytest.skip(f"No known facts for {sample_pdf.name}.")
    return facts


# ---------------------------------------------------------------------------
# Generic: any PDF
# ---------------------------------------------------------------------------


def test_all_pages_and_content_are_preserved(
    enriched: EnrichedDocument, sample_extraction: ExtractionResult
) -> None:
    data = enriched.to_dict()

    assert len(enriched.pages) == sample_extraction.total_pages
    assert [p.page_number for p in enriched.pages] == [
        p.page_number for p in sample_extraction.pages
    ]
    assert [p["markdown"] for p in data["pages"]] == [
        p.markdown for p in sample_extraction.pages
    ]


def test_fingerprint_is_sha256_of_the_file_and_unverified(
    enriched: EnrichedDocument, sample_pdf: Path
) -> None:
    fingerprint = enriched.document.source_fingerprint

    assert fingerprint.sha256 == hashlib.sha256(sample_pdf.read_bytes()).hexdigest()
    assert fingerprint.verified is False  # AFT-003 records no fingerprint yet
    assert fingerprint.basis == "supplied-pdf"


def test_chapters_only_on_chapter_labelled_pages(enriched: EnrichedDocument) -> None:
    for page in enriched.pages:
        kind = page.printed_page.kind if page.printed_page else None
        if kind == "chapter":
            assert page.chapter is not None, page.page_number
            assert str(page.chapter.number) == page.printed_page.prefix
        else:
            assert page.chapter is None, page.page_number


# ---------------------------------------------------------------------------
# Known publication
# ---------------------------------------------------------------------------


def test_document_metadata(enriched: EnrichedDocument, known: dict) -> None:
    doc = enriched.document
    for field, expected in known["document"].items():
        assert getattr(doc, field) == expected, field
    date = doc.publication_date
    assert (date.value, date.precision) == known["publication_date"]
    # Embedded metadata is kept separately and not used for official fields.
    assert enriched.extraction.metadata["title"] != doc.title


def test_only_expected_warning(enriched: EnrichedDocument, known: dict) -> None:
    assert len(enriched.document.warnings) == 1
    assert "NOT verified" in enriched.document.warnings[0]


def test_printed_page_statistics(enriched: EnrichedDocument, known: dict) -> None:
    kinds = Counter(
        p.printed_page.kind if p.printed_page else None for p in enriched.pages
    )
    assert dict(kinds) == known["label_kinds"]


def test_chapter_statistics(enriched: EnrichedDocument, known: dict) -> None:
    chapters = {p.chapter.number for p in enriched.pages if p.chapter}
    assert chapters == set(range(1, known["chapters"] + 1))
    assert all(
        p.chapter.method == "printed-label" and not p.chapter.inferred
        for p in enriched.pages
        if p.chapter
    )
    assert all(p.chapter.title for p in enriched.pages if p.chapter)


def test_reference_pages(enriched: EnrichedDocument, known: dict) -> None:
    for number, (label, chapter, title) in known["reference_pages"].items():
        page = enriched.pages[number - 1]
        assert page.page_number == number
        assert (page.printed_page.label if page.printed_page else None) == label, number
        assert (page.chapter.number if page.chapter else None) == chapter, number
        assert (page.chapter.title if page.chapter else None) == title, number
