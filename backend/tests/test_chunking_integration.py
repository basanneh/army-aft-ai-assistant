"""Integration tests: chunking a real publication (opt-in, AFT-008).

    AFT_SAMPLE_PDF="../data/raw/ATP 7-22.02.pdf" uv run pytest -m integration

Extract (shared session fixture) -> enrich -> clean -> segment -> chunk with
every strategy, all in a temporary directory: ``data/processed`` is never
read or written.

Provenance is checked with an **independent oracle**: every cleaned page is
rebuilt from the chunks' page spans alone, without the chunker's code.
The chunk counts are regression baselines for this publication, not
retrieval-quality targets.
"""

import hashlib
import time
import tracemalloc
from pathlib import Path

import pytest

from backend.ingestion import (
    ChunkedDocument,
    ChunkingConfig,
    CleanedDocument,
    ExtractionResult,
    SegmentedDocument,
    chunk_document,
    chunk_segmented_file,
    clean_enriched_file,
    enrich,
    load_chunked_json,
    load_cleaned_json,
    save_chunked_json,
    save_cleaned_json,
    save_enriched_json,
    save_segmented_json,
    segment_cleaned_file,
    verify_chunked_against_source,
)
from backend.ingestion.pdf_extractor import parse_checkpoint_json

pytestmark = [pytest.mark.integration, pytest.mark.slow]

CONFIGS = {
    "fixed": ChunkingConfig("fixed", chunk_size=1000),
    "sliding": ChunkingConfig("sliding", chunk_size=1000, overlap=150),
    "recursive": ChunkingConfig(),  # the experimental default
}

# ATP 7-22.02, chunk size 1000 (regression baselines).
KNOWN = {
    "sections": 414,
    "source_chars": 394_501,  # cleaned page characters (AFT-006/007)
    "separator_chars": 278,  # 139 page separators of 2 characters (AFT-007)
    "chunks": {"fixed": 643, "sliding": 658, "recursive": 667},
    "generated_chars": {"fixed": 394_779, "sliding": 431_379, "recursive": 394_779},
    "heading_only_chunks": 40,
}


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("chunking")


@pytest.fixture(scope="module")
def cleaned_path(
    sample_extraction: ExtractionResult, sample_pdf: Path, workspace: Path
) -> Path:
    enriched = enrich(sample_extraction, sample_pdf)
    enriched_path = save_enriched_json(enriched, workspace / "sample.enriched.json")
    return save_cleaned_json(
        clean_enriched_file(enriched_path), workspace / "sample.cleaned.json"
    )


@pytest.fixture(scope="module")
def segmented_path(cleaned_path: Path, workspace: Path) -> Path:
    return save_segmented_json(
        segment_cleaned_file(cleaned_path), workspace / "sample.segmented.json"
    )


@pytest.fixture(scope="module")
def runs(segmented_path: Path, workspace: Path) -> dict[str, dict]:
    """Chunk with each strategy; record hashes, timing and peak memory.

    Peak memory is traced for chunking only (the segmented document is
    parsed first): ``read_bounded_bytes`` asks for a 256 MiB buffer on every
    read (AFT-029 debt), which would hide the chunker's own use.
    """
    raw = segmented_path.read_bytes()
    segmented = SegmentedDocument.from_dict(parse_checkpoint_json(raw, "segmented"))
    result = {}
    for name, config in CONFIGS.items():
        before = hashlib.sha256(segmented_path.read_bytes()).hexdigest()
        started = time.perf_counter()
        chunked = chunk_segmented_file(segmented_path, config)
        seconds = time.perf_counter() - started
        tracemalloc.start()
        traced = chunk_document(segmented, chunked.source, config)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert traced == chunked
        output = save_chunked_json(chunked, workspace / f"sample.{name}.chunked.json")
        result[name] = {
            "chunked": chunked,
            "output": output,
            "input_sha256_before": before,
            "seconds": seconds,
            "peak_bytes": peak,
        }
    return result


@pytest.fixture(scope="module")
def cleaned(cleaned_path: Path) -> CleanedDocument:
    return load_cleaned_json(cleaned_path)


@pytest.mark.parametrize("name", CONFIGS)
def test_known_counts(runs: dict, name: str) -> None:
    stats = runs[name]["chunked"].stats
    assert stats["input_sections"] == stats["chunked_sections"] == KNOWN["sections"]
    assert stats["skipped_sections"] == 0
    assert stats["source_chars"] == KNOWN["source_chars"]
    assert stats["separator_chars"] == KNOWN["separator_chars"]
    assert stats["chunks"] == KNOWN["chunks"][name]
    assert stats["generated_chars"] == KNOWN["generated_chars"][name]
    assert stats["heading_only_chunks"] == KNOWN["heading_only_chunks"]
    assert stats["chunk_chars"]["max"] <= 1000


def test_recursive_never_splits_inside_a_word(runs: dict) -> None:
    counts = runs["recursive"]["chunked"].stats["warnings_by_code"]
    assert counts["mid-word-split"] == 0
    fixed = runs["fixed"]["chunked"].stats["warnings_by_code"]
    assert fixed["mid-word-split"] > 0  # the comparison the strategy is for


@pytest.mark.parametrize("name", CONFIGS)
def test_every_cleaned_page_is_rebuilt_from_chunk_spans(
    runs: dict, cleaned: CleanedDocument, name: str
) -> None:
    """Independent oracle: page text from chunk spans only."""
    chunked: ChunkedDocument = runs[name]["chunked"]
    covered: dict[int, dict[int, str]] = {}
    for chunk in chunked.chunks:
        position = 0
        for span in chunk.source_spans:
            # The span's characters appear in the chunk text, in order.
            piece = cleaned.pages[span.page_number - 1].markdown[span.start : span.end]
            found = chunk.text.index(piece, position)
            position = found + len(piece)
            characters = covered.setdefault(span.page_number, {})
            for offset, char in enumerate(piece, span.start):
                assert characters.setdefault(offset, char) == char
    for page in cleaned.pages:
        characters = covered.get(page.page_number, {})
        assert "".join(characters[i] for i in sorted(characters)) == page.markdown
        assert sorted(characters) == list(range(len(page.markdown)))


@pytest.mark.parametrize("name", CONFIGS)
def test_chunks_never_cross_sections_or_regions(runs: dict, name: str) -> None:
    chunked: ChunkedDocument = runs[name]["chunked"]
    region = {section.section_id: section.region for section in chunked.sections}
    for chunk in chunked.chunks:
        for span in chunk.source_spans:
            assert (
                chunked.pages[span.page_number - 1].region == region[chunk.section_id]
            )


@pytest.mark.parametrize("name", CONFIGS)
def test_output_round_trips_and_verifies_against_its_source(
    runs: dict, segmented_path: Path, name: str
) -> None:
    loaded = load_chunked_json(runs[name]["output"])
    assert loaded == runs[name]["chunked"]
    verify_chunked_against_source(loaded, segmented_path)


def test_chunking_is_deterministic(
    runs: dict, segmented_path: Path, workspace: Path
) -> None:
    again = save_chunked_json(
        chunk_segmented_file(segmented_path, CONFIGS["recursive"]),
        workspace / "again.chunked.json",
    )
    assert again.read_bytes() == runs["recursive"]["output"].read_bytes()


def test_input_checkpoint_is_unchanged(runs: dict, segmented_path: Path) -> None:
    after = hashlib.sha256(segmented_path.read_bytes()).hexdigest()
    assert all(run["input_sha256_before"] == after for run in runs.values())


def test_resources(runs: dict, cleaned: CleanedDocument) -> None:
    text_chars = sum(len(page.markdown) for page in cleaned.pages)
    for run in runs.values():
        assert run["seconds"] < 10
        # Reported in the README: peak traced memory relative to the page text.
        assert run["peak_bytes"] < 30 * text_chars
        assert run["output"].stat().st_size < 10 * text_chars
