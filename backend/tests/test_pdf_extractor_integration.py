"""Integration tests against a real publication (opt-in).

Set ``AFT_SAMPLE_PDF`` to a local PDF path to run them::

    AFT_SAMPLE_PDF="../data/raw/ATP 7-22.02.pdf" uv run pytest -m integration

The document is extracted once per module (about 2-3 minutes for ATP 7-22.02).

Native PyMuPDF ``get_text()`` of the same page is used as a *comparison
baseline*, not as ground truth: it has its own artifacts (for example, it
renders Wingdings bullet glyphs as ``z``). Layout box classes are model
predictions, so no test asserts a specific class; only structural invariants
and text content are asserted.
"""

import os
import re
from collections import Counter
from pathlib import Path

import pymupdf
import pytest

from backend.ingestion import ExtractionResult, PageText, extract_pdf

pytestmark = [pytest.mark.integration, pytest.mark.slow]

# Facts about specific publications, verified against the PDF. Used only by the
# publication-specific tests; the extractor itself assumes nothing.
KNOWN_PUBLICATIONS = {
    "ATP 7-22.02.pdf": {
        "total_pages": 264,
        "blank_pages": [263],
        # These pages' embedded fonts lack a Unicode mapping, so *both* native
        # PyMuPDF and PyMuPDF4LLM produce unreadable text (a source-PDF issue).
        "garbled_text_layer_pages": [261, 264],
    },
}

# Letters/digits only, so Markdown markers ("**", "_") never join a token.
_WORD = re.compile(r"[^\W_]{2,}")
_DIGITS = re.compile(r"\d+")
_ON_COUNT = re.compile(r"On count (\d+)")


@pytest.fixture(scope="module")
def sample_pdf() -> Path:
    sample = os.environ.get("AFT_SAMPLE_PDF")
    if not sample or not Path(sample).is_file():
        pytest.skip("Set AFT_SAMPLE_PDF to a local PDF path to run this test.")
    return Path(sample)


@pytest.fixture(scope="module")
def result(sample_pdf: Path) -> ExtractionResult:
    return extract_pdf(sample_pdf)


@pytest.fixture(scope="module")
def native_text(sample_pdf: Path) -> dict[int, str]:
    """Baseline: native plain text per physical page number (test-only)."""
    with pymupdf.open(sample_pdf) as doc:
        return {page.number + 1: page.get_text() for page in doc}


@pytest.fixture(scope="module")
def known(sample_pdf: Path) -> dict:
    facts = KNOWN_PUBLICATIONS.get(sample_pdf.name)
    if facts is None:
        pytest.skip(f"No known facts for {sample_pdf.name}.")
    return facts


def _page(result: ExtractionResult, number: int) -> PageText:
    return result.pages[number - 1]


def _plain(markdown: str) -> str:
    """Drop Markdown emphasis markers and collapse whitespace, for comparisons."""
    return " ".join(re.sub(r"[*_]", "", markdown).split())


def _word_recall(baseline: str, markdown: str) -> float:
    expected = Counter(w.lower() for w in _WORD.findall(baseline))
    found = Counter(w.lower() for w in _WORD.findall(markdown))
    total = sum(expected.values())
    if total == 0:
        return 1.0
    return sum(min(count, found[w]) for w, count in expected.items()) / total


def _table_rows(markdown: str) -> list[list[str]]:
    """Parse Markdown table rows into normalized cells (separator rows skipped)."""
    rows = []
    for line in markdown.splitlines():
        if not line.startswith("|") or set(line) <= {"|", "-", " "}:
            continue
        cells = line.strip().strip("|").split("|")
        rows.append([_plain(cell.replace("<br>", " ")) for cell in cells])
    return rows


def _squash(text: str) -> str:
    """Remove all whitespace: compares cells without asserting on spacing."""
    return "".join(text.split()).lower()


# ---------------------------------------------------------------------------
# Generic: any PDF
# ---------------------------------------------------------------------------


def test_every_page_is_extracted_in_order(result: ExtractionResult) -> None:
    assert result.total_pages > 0
    assert len(result.pages) == result.total_pages
    assert [p.page_number for p in result.pages] == list(
        range(1, result.total_pages + 1)
    )


def test_offsets_are_valid_on_every_page(result: ExtractionResult) -> None:
    for page in result.pages:
        boxes = page.page_boxes
        if not boxes:
            assert page.is_blank, f"page {page.page_number}: text but no boxes"
            continue
        assert boxes[0].start == 0, f"page {page.page_number}"
        assert boxes[-1].end == len(page.markdown), f"page {page.page_number}"
        for box, following in zip(boxes, boxes[1:], strict=False):
            assert 0 <= box.start <= box.end <= len(page.markdown)
            assert box.end == following.start, f"page {page.page_number}"


def test_metadata_and_provenance_are_present(result: ExtractionResult) -> None:
    assert "file_path" not in result.metadata
    assert {"format", "title", "author", "creationDate"} <= set(result.metadata)
    assert result.extractor.ocr_enabled is False


# ---------------------------------------------------------------------------
# Known publication: ATP 7-22.02
# ---------------------------------------------------------------------------


def test_known_page_count_and_blank_pages(result: ExtractionResult, known) -> None:
    assert result.total_pages == known["total_pages"]
    assert len(result.pages) == known["total_pages"]
    assert result.blank_page_numbers == known["blank_pages"]
    for number in known["blank_pages"]:
        page = _page(result, number)
        assert page.page_number == number  # retained, not dropped
        assert page.page_boxes == ()


def test_word_recall_against_native_baseline(
    result: ExtractionResult, native_text, known
) -> None:
    skip = set(known["garbled_text_layer_pages"])
    scores = {
        page.page_number: _word_recall(native_text[page.page_number], page.markdown)
        for page in result.pages
        if page.page_number not in skip
    }
    low = {n: round(s, 4) for n, s in scores.items() if s < 0.97}
    assert not low, f"pages below 0.97 word recall vs native baseline: {low}"
    overall = sum(scores.values()) / len(scores)
    assert overall >= 0.999, f"document word recall {overall:.4f} < 0.999"


def test_numeric_values_are_preserved(
    result: ExtractionResult, native_text, known
) -> None:
    skip = set(known["garbled_text_layer_pages"])
    for page in result.pages:
        if page.page_number in skip:
            continue
        expected = Counter(_DIGITS.findall(native_text[page.page_number]))
        found = Counter(_DIGITS.findall(page.markdown))
        missing = expected - found
        assert not missing, f"page {page.page_number}: missing numbers {missing}"


def test_exercise_instruction_order_matches_baseline(
    result: ExtractionResult, native_text, known
) -> None:
    checked = 0
    for page in result.pages:
        expected = _ON_COUNT.findall(native_text[page.page_number])
        if not expected:
            continue
        checked += 1
        assert _ON_COUNT.findall(page.markdown) == expected, (
            f"page {page.page_number}: count sequence differs from baseline"
        )
    assert checked > 0


def test_headings_and_captions_are_preserved(
    result: ExtractionResult, native_text, known
) -> None:
    # Physical page 76 (printed 5-12): the Swimmer and 8-Count T Push-Up.
    page = _page(result, 76)
    for expected in (
        "4. SWIMMER",
        "Figure 5-14. CD2.4 Swimmer",
        "5. 8-COUNT T PUSH-UP",
        "5-22. The Swimmer is the fourth exercise in Conditioning Drill 2.",
    ):
        assert expected in " ".join(native_text[76].split())  # baseline agrees
        assert expected in _plain(page.markdown)


def test_table_rows_and_columns_stay_associated(
    result: ExtractionResult, known
) -> None:
    # Physical page 29: Preparation Drill variations, four columns.
    rows = _table_rows(_page(result, 29).markdown)
    header = rows[0]
    assert "(Standard)" in header[0]
    assert "(Power-focused)" in header[1]
    assert "(Condensed time)" in header[2]
    assert "(Special conditioning)" in header[3]
    squashed = [[_squash(cell) for cell in row] for row in rows]
    assert [
        _squash(c)
        for c in (
            "Rower 10 reps",
            "Forward lunge 10 reps",
            "Prone row 5 reps",
            "Rower(mod)",
        )
    ] in squashed
    assert [
        _squash(c) for c in ("Push-up 10 reps", "", "", "Push-up (mod)")
    ] in squashed

    # Physical page 30: drill / description pairs.
    pairs = {
        _squash(row[0]): _squash(row[1])
        for row in _table_rows(_page(result, 30).markdown)
        if len(row) == 2
    }
    assert pairs[_squash("Foot March")] == _squash(
        "Sustained aerobic training that builds tolerance for dismounted operations."
    )
