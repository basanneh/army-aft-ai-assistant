"""Integration tests: cleaning a real publication (opt-in, AFT-006).

    AFT_SAMPLE_PDF="../data/raw/ATP 7-22.02.pdf" uv run pytest -m integration

Extract (shared session fixture) -> enrich -> save 2.1 -> clean -> save 2.2,
all in a temporary directory: ``data/processed`` is never read or written.

Content preservation is checked with an **independent oracle** (C8), not with
the cleaner's own code: after cutting the removed spans out of the original
Markdown, the ordered non-blank lines must equal those of the cleaned Markdown
up to NFC and trailing whitespace (the only permitted changes), and targeted
sequences (paragraph identifiers, headings, table rows, movement counts,
cautions, captions, fractions) must survive in order.
"""

import hashlib
import json
import re
import time
import unicodedata
from collections.abc import Iterable
from pathlib import Path

import pytest

from backend.ingestion import (
    CleanedDocument,
    EnrichedDocument,
    ExtractionResult,
    clean_enriched_file,
    enrich,
    load_cleaned_json,
    normalize_markdown,
    save_cleaned_json,
    save_enriched_json,
    verify_cleaned_against_source,
)
from backend.ingestion.layout_text import inline_text
from backend.ingestion.publication_patterns import EXACT_DATE, MONTH_YEAR, parse_date

pytestmark = [pytest.mark.integration, pytest.mark.slow]

KNOWN_PUBLICATIONS = {
    "ATP 7-22.02.pdf": {
        "pages_by_status": {
            "originally-empty": (263,),
            "intentionally-blank": (
                16,
                18,
                20,
                32,
                88,
                148,
                168,
                206,
                236,
                248,
                250,
                254,
                256,
                262,
            ),
            "empty-after-cleaning": (264,),
        },  # fmt: skip
        "removed_elements_by_reason": {
            "printed-page-label": 245,
            "unreadable-text": 2,
            "blank-page-notice": 14,
            "running-chapter-header": 202,
            "running-section-header": 5,
            "running-publication-number": 244,
            "running-publication-date": 244,
        },
        # page -> reasons of the header/footer boxes kept, in order
        "preserved": {
            1: ["identity-evidence-page"],
            3: ["identity-evidence-page"] * 4,
            5: ["unrecognized-furniture"],  # "Contents"
            11: ["unrecognized-furniture"],  # "Contents"
            13: ["unrecognized-furniture"],  # "Contents"
            22: ["unrecognized-furniture"],  # "Introduction"
        },
        "replacement_characters": 343,
        "pages_with_replacement_characters": (
            45,
            69,
            83,
            121,
            125,
            130,
            171,
            174,
            185,
            190,
            193,
            195,
            199,
            202,
            261,
            264,
        ),  # fmt: skip
        "original_chars": 415_440,
        "cleaned_chars": 394_501,
    },
}

BLANK_NOTICE = re.compile(r"this page (?:is )?intentionally left blank\.?", re.I)

# Targeted sequences (C8): (name, pattern of a line that must survive in order)
SEQUENCES = {
    "paragraph identifiers": re.compile(r"^(?:- )?\d{1,2}-\d{1,3}\. "),
    "headings": re.compile(r"^#{1,6} "),
    "table rows": re.compile(r"^\|"),
    "nested list items": re.compile(r"^ +- "),
    "movement counts": re.compile(r"On counts? \d"),
    "cautions and warnings": re.compile(r"\b(?:caution|warning|danger)", re.I),
    "fractions": re.compile("[¼½¾]"),
    "replacement characters in body text": re.compile("�"),
}


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("cleaning")


@pytest.fixture(scope="module")
def enriched(sample_extraction: ExtractionResult, sample_pdf: Path) -> EnrichedDocument:
    return enrich(sample_extraction, sample_pdf)


@pytest.fixture(scope="module")
def enriched_path(enriched: EnrichedDocument, workspace: Path) -> Path:
    return save_enriched_json(enriched, workspace / "sample.enriched.json")


@pytest.fixture(scope="module")
def run(enriched_path: Path, workspace: Path) -> dict:
    """Clean once, save, and record input hashes and timing."""
    before = hashlib.sha256(enriched_path.read_bytes()).hexdigest()
    started = time.perf_counter()
    cleaned = clean_enriched_file(enriched_path)
    seconds = time.perf_counter() - started
    output = save_cleaned_json(cleaned, workspace / "sample.cleaned.json")
    return {
        "cleaned": cleaned,
        "output": output,
        "input_sha256_before": before,
        "seconds": seconds,
    }


@pytest.fixture(scope="module")
def cleaned(run: dict) -> CleanedDocument:
    return run["cleaned"]


@pytest.fixture(scope="module")
def known(sample_pdf: Path) -> dict:
    facts = KNOWN_PUBLICATIONS.get(sample_pdf.name)
    if facts is None:
        pytest.skip(f"No known facts for {sample_pdf.name}.")
    return facts


# ---------------------------------------------------------------------------
# Oracle (independent of the cleaner)
# ---------------------------------------------------------------------------


def kept_original(markdown: str, spans: Iterable[tuple[int, int]]) -> str:
    for start, end in sorted(spans, reverse=True):
        markdown = markdown[:start] + markdown[end:]
    return markdown


def comparable_lines(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return [line.rstrip(" \t") for line in text.split("\n") if line.strip(" \t")]


def matching_lines(text: str, pattern: re.Pattern[str]) -> list[str]:
    return [line for line in comparable_lines(text) if pattern.search(line)]


# ---------------------------------------------------------------------------
# Generic: any publication
# ---------------------------------------------------------------------------


def test_every_page_keeps_its_content_in_order(
    cleaned: CleanedDocument, enriched: EnrichedDocument
) -> None:
    for page, source in zip(cleaned.pages, enriched.extraction.pages, strict=True):
        spans = [(item.start, item.end) for item in page.removed_elements]
        expected = comparable_lines(kept_original(source.markdown, spans))
        assert comparable_lines(page.markdown) == expected, page.page_number


@pytest.mark.parametrize("name", list(SEQUENCES))
def test_targeted_content_survives_in_order(
    cleaned: CleanedDocument, enriched: EnrichedDocument, name: str
) -> None:
    pattern = SEQUENCES[name]
    # Compared against the *full* original: nothing of this kind may be removed
    # as furniture. (Replacement characters are also in removed furniture, so
    # that sequence is compared against the kept text instead.)
    original: list[str] = []
    result: list[str] = []
    for page, source in zip(cleaned.pages, enriched.extraction.pages, strict=True):
        spans = (
            [(item.start, item.end) for item in page.removed_elements]
            if name.startswith("replacement")
            else []
        )
        original += matching_lines(kept_original(source.markdown, spans), pattern)
        result += matching_lines(page.markdown, pattern)
    assert result == original
    if name != "replacement characters in body text":
        assert result, f"no {name} found: the pattern is wrong for this document"


def test_every_caption_survives_in_order(
    cleaned: CleanedDocument, enriched: EnrichedDocument
) -> None:
    checked = 0
    for page, source in zip(cleaned.pages, enriched.extraction.pages, strict=True):
        position = 0
        for box in source.page_boxes:
            if box.category != "caption":
                continue
            for line in comparable_lines(source.box_text(box)):
                found = page.markdown.find(line, position)
                assert found >= 0, (page.page_number, box.index)
                position = found + len(line)
                checked += 1
    assert checked > 0


def test_removed_elements_are_exact_slices_of_recognized_furniture(
    cleaned: CleanedDocument, enriched: EnrichedDocument
) -> None:
    document = enriched.document
    for page, source in zip(cleaned.pages, enriched.extraction.pages, strict=True):
        for item in page.removed_elements:
            box = source.page_boxes[item.box_index]
            assert (box.category, box.start, box.end) == (
                item.category,
                item.start,
                item.end,
            )
            assert source.markdown[item.start : item.end] == item.text
            text = inline_text(item.text)
            key = text.casefold()
            label, chapter = page.printed_page, page.chapter
            allowed = {
                "printed-page-label": label is not None and text == label.label,
                "unreadable-text": not text.replace("�", "").strip(),
                "blank-page-notice": bool(BLANK_NOTICE.fullmatch(text)),
                "running-chapter-header": chapter is not None
                and key
                in {f"chapter {chapter.number}", (chapter.title or "").casefold()},
                "running-section-header": label is not None
                and key == (label.prefix or "").casefold(),
                "running-publication-number": key
                == (document.publication_number or "").casefold(),
                "running-publication-date": document.publication_date is not None
                and bool(EXACT_DATE.fullmatch(text) or MONTH_YEAR.fullmatch(text))
                and (parse_date(text) or ("",))[0].startswith(
                    document.publication_date.value
                ),
            }
            assert allowed[item.reason], (page.page_number, item.reason, text)


def test_identity_and_page_metadata_are_retained(
    cleaned: CleanedDocument, enriched: EnrichedDocument
) -> None:
    assert cleaned.document == enriched.document
    for page, meta in zip(cleaned.pages, enriched.pages, strict=True):
        assert (page.page_number, page.printed_page, page.chapter) == (
            meta.page_number,
            meta.printed_page,
            meta.chapter,
        )


def test_cleaning_is_deterministic_and_idempotent(
    run: dict, enriched_path: Path, workspace: Path
) -> None:
    again = save_cleaned_json(
        clean_enriched_file(enriched_path), workspace / "again.cleaned.json"
    )
    assert again.read_bytes() == run["output"].read_bytes()
    for page in run["cleaned"].pages:
        assert normalize_markdown(page.markdown) == page.markdown


def test_output_round_trips_and_verifies_against_its_source(
    run: dict, enriched_path: Path
) -> None:
    loaded = load_cleaned_json(run["output"])

    assert loaded == run["cleaned"]
    verify_cleaned_against_source(loaded, enriched_path)
    assert loaded.source.sha256 == run["input_sha256_before"]


def test_input_checkpoint_is_unchanged(run: dict, enriched_path: Path) -> None:
    after = hashlib.sha256(enriched_path.read_bytes()).hexdigest()
    assert after == run["input_sha256_before"]


def test_cleaning_is_fast(run: dict) -> None:
    assert run["seconds"] < 10


# ---------------------------------------------------------------------------
# Known publication facts
# ---------------------------------------------------------------------------


def test_known_page_statuses(cleaned: CleanedDocument, known: dict) -> None:
    by_status = dict(cleaned.stats.pages_by_status)
    for status, pages in known["pages_by_status"].items():
        assert by_status[status] == pages
    special = {n for pages in known["pages_by_status"].values() for n in pages}
    assert by_status["content"] == tuple(
        n for n in range(1, len(cleaned.pages) + 1) if n not in special
    )


def test_known_removals_and_preservations(
    cleaned: CleanedDocument, known: dict
) -> None:
    assert (
        dict(cleaned.stats.removed_elements_by_reason)
        == (known["removed_elements_by_reason"])
    )
    preserved = {
        page.page_number: [item.reason for item in page.preserved_elements]
        for page in cleaned.pages
        if page.preserved_elements
    }
    assert preserved == known["preserved"]


def test_known_identity_text_is_kept_on_cover_and_title_page(
    cleaned: CleanedDocument,
) -> None:
    cover, title_page = cleaned.pages[0].markdown, cleaned.pages[2].markdown

    assert "ATP 7-22.02" in cover
    assert "HOLISTIC HEALTH AND FITNESS DRILLS AND EXERCISES" in cover
    assert "Army Techniques Publication No. 7-22.02" in title_page
    assert "1 October 2020" in title_page
    for page in cleaned.pages[3:]:
        assert "**1 October 2020**" not in page.markdown


def test_known_statistics(cleaned: CleanedDocument, known: dict, run: dict) -> None:
    stats = cleaned.stats

    assert stats.original_chars == known["original_chars"]
    assert stats.cleaned_chars == known["cleaned_chars"]
    assert stats.replacement_characters == known["replacement_characters"]
    assert (
        stats.pages_with_replacement_characters
        == (known["pages_with_replacement_characters"])
    )
    # Reported for the story's verification record (pytest -s shows it).
    print(json.dumps({"seconds": round(run["seconds"], 3)}))
