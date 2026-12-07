"""Integration tests: segmenting a real publication (opt-in, AFT-007).

    AFT_SAMPLE_PDF="../data/raw/ATP 7-22.02.pdf" uv run pytest -m integration

Extract (shared session fixture) -> enrich -> save 2.1 -> clean -> save 2.2
-> segment -> save 2.3, all in a temporary directory: ``data/processed`` is
never read or written.

Ownership and boundaries are checked with an **independent oracle**, not
with the segmenter's code: a plain line scanner finds heading lines, and the
pages are rebuilt from the raw spans by separate code.
"""

import hashlib
import re
import time
import tracemalloc
from pathlib import Path

import pytest

from backend.ingestion import (
    CleanedDocument,
    EnrichedDocument,
    ExtractionResult,
    SegmentedDocument,
    clean_enriched_file,
    enrich,
    load_segmented_json,
    save_cleaned_json,
    save_enriched_json,
    save_segmented_json,
    segment_cleaned_file,
    segment_document,
    verify_segmented_against_source,
)
from backend.ingestion.pdf_extractor import parse_checkpoint_json

pytestmark = [pytest.mark.integration, pytest.mark.slow]

KNOWN_PUBLICATIONS = {
    "ATP 7-22.02.pdf": {
        "headed_sections": 412,
        "preambles": ["front-matter/preamble", "unassigned-p261/preamble"],
        "regions": ["front-matter"]
        + [f"chapter-{n}" for n in range(1, 18)]
        + ["source-notes", "glossary", "references", "index", "unassigned-p261"],
        "sections_by_level": {"1": 1, "2": 2, "3": 27, "4": 234, "5": 100, "6": 48},
        "max_depth": 2,
        "chapter_label_inversions": 17,
        # The first drill group of a chapter: level 5, parent level 3, followed
        # by its level-4 exercises (reported, not repaired).
        "drill_group_inversions": [
            "chapter-2/positions-and-grips/positions",
            "chapter-3/preparation-drills/the-preparation-drill",
            "chapter-4/stability-drills/hip-stability-drill-hsd",
            "chapter-5/conditioning-drills/conditioning-drill-1-cd1",
            "chapter-6/climbing-and-guerilla-drills/climbing-drill-1-cl1",
            "chapter-7/running-drills/running-drill-1-foot-strike-rud1",
            "chapter-8/military-movement-drills/military-movement-drill-1-mmd1",
            "chapter-9/medicine-ball-drills/medicine-ball-drill-1-mb1",
            "chapter-10/suspension-training-drills/suspension-training-drill-1-st1",
            "chapter-11/landmine-drills/landmine-drill-1-lm1",
            "chapter-16/recovery-drills/the-recovery-drill",
        ],
        "other_inversions": ["front-matter/headquarters-department-of-the-army"],
        # Known limitation (deferred to AFT-009): later drill groups follow an
        # exercise and are syntactically indistinguishable from NOTES/CAUTION
        # children, so they are parented under the previous exercise.
        "drill_groups_under_an_exercise": 18,
        "repeated_in_chapter_6": [
            "chapter-6/climbing-and-guerilla-drills/2-heel-hook",
            "chapter-6/climbing-and-guerilla-drills/2-heel-hook~2",
        ],
        "pages_without_content": [16, 18, 20, 32, 88, 148, 168, 206, 236, 248,
                                  250, 254, 256, 262, 263, 264],
        "damaged_sections": 16,
    },
}  # fmt: skip

_HEADING_LINE = re.compile(r"(#{1,6}) ")


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("segmentation")


@pytest.fixture(scope="module")
def cleaned_path(
    sample_extraction: ExtractionResult, sample_pdf: Path, workspace: Path
) -> Path:
    enriched: EnrichedDocument = enrich(sample_extraction, sample_pdf)
    enriched_path = save_enriched_json(enriched, workspace / "sample.enriched.json")
    cleaned = clean_enriched_file(enriched_path)
    return save_cleaned_json(cleaned, workspace / "sample.cleaned.json")


@pytest.fixture(scope="module")
def cleaned(cleaned_path: Path) -> CleanedDocument:
    from backend.ingestion import load_cleaned_json

    return load_cleaned_json(cleaned_path)


@pytest.fixture(scope="module")
def run(cleaned_path: Path, workspace: Path) -> dict:
    """Segment once, save, and record input hash, timing and peak memory.

    Peak memory is traced for parsing, 2.2 validation and segmentation only:
    ``read_bounded_bytes`` (AFT-006) asks for a 256 MiB buffer on every read
    (virtual, mostly untouched; recorded as technical debt), which would hide
    the segmenter's own use.
    """
    raw = cleaned_path.read_bytes()
    before = hashlib.sha256(raw).hexdigest()
    started = time.perf_counter()
    segmented = segment_cleaned_file(cleaned_path)
    seconds = time.perf_counter() - started
    tracemalloc.start()
    traced = segment_document(
        CleanedDocument.from_dict(parse_checkpoint_json(raw, "cleaned")),
        segmented.source,
    )
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert traced == segmented
    output = save_segmented_json(segmented, workspace / "sample.segmented.json")
    return {
        "segmented": segmented,
        "output": output,
        "input_sha256_before": before,
        "seconds": seconds,
        "peak_bytes": peak,
    }


@pytest.fixture(scope="module")
def segmented(run: dict) -> SegmentedDocument:
    return run["segmented"]


@pytest.fixture(scope="module")
def known(sample_pdf: Path) -> dict:
    facts = KNOWN_PUBLICATIONS.get(sample_pdf.name)
    if facts is None:
        pytest.skip(f"No known facts for {sample_pdf.name}.")
    return facts


# ---------------------------------------------------------------------------
# Oracle (independent of the segmenter)
# ---------------------------------------------------------------------------


def oracle_heading_offsets(markdown: str) -> list[int]:
    """Offsets of lines starting with 1-6 '#' and a space (no indentation).

    Valid for publications without protected blocks, container headings or
    indented headings; the test checks those preconditions first.
    """
    offsets, position = [], 0
    for line in markdown.split("\n"):
        if _HEADING_LINE.match(line):
            offsets.append(position)
        position += len(line) + 1
    return offsets


def oracle_pages(segmented: SegmentedDocument) -> dict[int, str]:
    pieces: dict[int, list[tuple[int, int, str]]] = {}
    for section in segmented.sections:
        cursor = 0
        for index, span in enumerate(section.source_spans):
            if index:
                assert section.markdown[cursor : cursor + 2] == "\n\n"
                cursor += 2
            length = span.end - span.start
            pieces.setdefault(span.page_number, []).append(
                (span.start, span.end, section.markdown[cursor : cursor + length])
            )
            cursor += length
        assert cursor == len(section.markdown)
    pages = {}
    for number, items in pieces.items():
        items.sort()
        position = 0
        for start, end, _ in items:
            assert start == position, (number, start, position)  # no gap/overlap
            position = end
        pages[number] = "".join(text for _, _, text in items)
    return pages


# ---------------------------------------------------------------------------
# Generic: any publication
# ---------------------------------------------------------------------------


def test_every_page_is_owned_exactly_once_and_rebuilt_exactly(
    segmented: SegmentedDocument, cleaned: CleanedDocument
) -> None:
    rebuilt = oracle_pages(segmented)
    for page in cleaned.pages:
        assert rebuilt.get(page.page_number, "") == page.markdown, page.page_number
    total = sum(len(page.markdown) for page in cleaned.pages)
    assert segmented.stats["owned_chars"] == total


def test_boundaries_match_the_oracle(
    segmented: SegmentedDocument, cleaned: CleanedDocument
) -> None:
    text = "\n".join(page.markdown for page in cleaned.pages)
    # Preconditions for the simple scanner: no fences, <pre>/<div> blocks,
    # multi-line comments or indented headings (single-line comments are fine).
    if re.search(r"(?m)^ {0,3}(```|~~~|<pre|<div|<!--(?!.*-->))|^ {1,3}#", text):
        pytest.skip("publication has protected blocks or indented headings")
    expected = [
        (page.page_number, offset)
        for page in cleaned.pages
        for offset in oracle_heading_offsets(page.markdown)
    ]
    actual = [
        (section.start_page, section.source_spans[0].start)
        for section in segmented.sections
        if section.heading is not None
    ]
    assert actual == expected


def test_identity_and_page_metadata_are_preserved(
    segmented: SegmentedDocument, cleaned: CleanedDocument
) -> None:
    assert segmented.document == cleaned.document
    for page, source in zip(segmented.pages, cleaned.pages, strict=True):
        assert (page.page_number, page.printed_page, page.chapter, page.status) == (
            source.page_number,
            source.printed_page,
            source.chapter,
            source.status,
        )
    for section in segmented.sections:
        assert section.chapter == cleaned.pages[section.start_page - 1].chapter


def test_chapters_and_regions_never_connect(segmented: SegmentedDocument) -> None:
    by_id = {section.section_id: section for section in segmented.sections}
    for section in segmented.sections:
        if section.parent_section_id is not None:
            parent = by_id[section.parent_section_id]
            assert parent.region == section.region
            assert parent.ordinal < section.ordinal


def test_output_round_trips_and_verifies_against_its_source(
    run: dict, cleaned_path: Path
) -> None:
    loaded = load_segmented_json(run["output"])
    assert loaded == run["segmented"]
    verify_segmented_against_source(loaded, cleaned_path)


def test_segmentation_is_deterministic(
    run: dict, cleaned_path: Path, workspace: Path
) -> None:
    again = save_segmented_json(
        segment_cleaned_file(cleaned_path), workspace / "again.segmented.json"
    )
    assert again.read_bytes() == run["output"].read_bytes()


def test_input_checkpoint_is_unchanged(run: dict, cleaned_path: Path) -> None:
    after = hashlib.sha256(cleaned_path.read_bytes()).hexdigest()
    assert after == run["input_sha256_before"]


def test_resources(run: dict, cleaned: CleanedDocument) -> None:
    text_chars = sum(len(page.markdown) for page in cleaned.pages)
    assert run["seconds"] < 10
    # Reported in the README: parse + validate + segment, relative to the text.
    assert run["peak_bytes"] < 20 * text_chars


# ---------------------------------------------------------------------------
# Known publication facts
# ---------------------------------------------------------------------------


def test_known_sections_and_regions(segmented: SegmentedDocument, known: dict) -> None:
    stats = segmented.stats
    assert stats["heading_sections"] == known["headed_sections"]
    preambles = [s.section_id for s in segmented.sections if s.kind == "preamble"]
    assert preambles == known["preambles"]
    assert [region["key"] for region in stats["regions"]] == known["regions"]
    assert dict(stats["sections_by_level"]) == known["sections_by_level"]
    assert stats["max_depth"] == known["max_depth"]
    assert list(stats["pages_without_content"]) == known["pages_without_content"]
    assert stats["sections_with_replacement_characters"] == known["damaged_sections"]


def test_known_inversions(segmented: SegmentedDocument, known: dict) -> None:
    inversions = segmented.stats["level_inversions"]
    labels = [i for i in inversions if i["chapter_label"]]
    assert len(labels) == known["chapter_label_inversions"]
    others = [i["section_id"] for i in inversions if not i["chapter_label"]]
    assert others == known["other_inversions"] + known["drill_group_inversions"]


def test_known_drill_group_limitation(
    segmented: SegmentedDocument, known: dict
) -> None:
    by_id = {section.section_id: section for section in segmented.sections}
    under_exercise = [
        section
        for section in segmented.sections
        if section.heading is not None
        and section.heading.level == 5
        and section.parent_section_id is not None
        and by_id[section.parent_section_id].heading is not None
        and by_id[section.parent_section_id].heading.level == 4  # type: ignore[union-attr]
        and re.search(r"\bDRILL\b", section.heading.title)
    ]
    assert len(under_exercise) == known["drill_groups_under_an_exercise"]


def test_known_repeated_titles_get_unique_ids(
    segmented: SegmentedDocument, known: dict
) -> None:
    ids = [section.section_id for section in segmented.sections]
    assert len(ids) == len(set(ids))
    for section_id in known["repeated_in_chapter_6"]:
        assert section_id in ids


def test_safety_text_is_preserved_in_sections(
    segmented: SegmentedDocument, cleaned: CleanedDocument
) -> None:
    pattern = re.compile(r"\b(?:CAUTION|WARNING|DANGER)S?\b")
    source = sum(len(pattern.findall(page.markdown)) for page in cleaned.pages)
    owned = sum(len(pattern.findall(s.markdown)) for s in segmented.sections)
    assert source > 0
    assert owned == source
