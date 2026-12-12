"""Integration test: contextualizing a real publication (opt-in, AFT-009).

    AFT_SAMPLE_PDF="../data/raw/ATP 7-22.02.pdf" uv run pytest -m integration

Extract (shared session fixture) -> enrich -> clean -> segment -> chunk
(recursive, 1000) -> contextualize, all in a temporary directory:
``data/processed`` is never read or written.

The counts are observations on ATP 7-22.02 (regression baselines), not
targets the rules were tuned to.
"""

import hashlib
from pathlib import Path

import pytest

from backend.ingestion import (
    ChunkingConfig,
    ExtractionResult,
    chunk_segmented_file,
    clean_enriched_file,
    contextualize_chunked_file,
    enrich,
    load_chunked_json,
    load_contextual_json,
    save_chunked_json,
    save_cleaned_json,
    save_contextual_json,
    save_enriched_json,
    save_segmented_json,
    segment_cleaned_file,
    verify_contextual_against_source,
)

pytestmark = [pytest.mark.integration, pytest.mark.slow]

KNOWN = {
    "chunks": 667,
    "drill_groups": 28,
    # Drill groups placed under the previous exercise by heading levels
    # (pinned by the AFT-007 segmentation integration test).
    "misparented_drill_groups": 18,
    "multi_page_chunks": 116,
    "whitespace_only_chunks": 1,
}
CD2 = "CONDITIONING DRILL 2 (CD2)"


@pytest.fixture(scope="module")
def chunked_path(
    sample_extraction: ExtractionResult,
    sample_pdf: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    workspace = tmp_path_factory.mktemp("contextual")
    enriched = save_enriched_json(
        enrich(sample_extraction, sample_pdf), workspace / "sample.enriched.json"
    )
    cleaned = save_cleaned_json(
        clean_enriched_file(enriched), workspace / "sample.cleaned.json"
    )
    segmented = save_segmented_json(
        segment_cleaned_file(cleaned), workspace / "sample.segmented.json"
    )
    return save_chunked_json(
        chunk_segmented_file(segmented, ChunkingConfig()),
        workspace / "sample.recursive-1000.chunked.json",
    )


def test_real_publication_is_fully_contextualized(chunked_path: Path) -> None:
    before = hashlib.sha256(chunked_path.read_bytes()).hexdigest()
    chunked = load_chunked_json(chunked_path)
    result = contextualize_chunked_file(chunked_path)
    output = save_contextual_json(
        result, chunked_path.with_name("sample.contextual.json")
    )

    # Every chunk is enriched; identity and content are unchanged.
    assert len(result.chunks) == len(chunked.chunks) == KNOWN["chunks"]
    for before_chunk, after in zip(chunked.chunks, result.chunks, strict=True):
        assert (after.chunk_id, after.text, after.text_sha256) == (
            before_chunk.chunk_id, before_chunk.text, before_chunk.text_sha256,
        )  # fmt: skip
        assert after.embedding_text.endswith(after.text)
    assert {c.document_id for c in result.chunks} == {"atp-7-22-02"}

    # Page references: one label entry per page, labels only from metadata.
    multi = [c for c in result.chunks if len(c.pages) > 1]
    assert len(multi) == KNOWN["multi_page_chunks"]
    for chunk in multi:
        assert [label.page_number for label in chunk.page_labels] == list(chunk.pages)
    whitespace = [c for c in result.chunks if c.whitespace_only]
    assert len(whitespace) == KNOWN["whitespace_only_chunks"]

    # Drill groups: observed counts, and the AFT-007 example corrected.
    groups = result.drill_groups
    assert len(groups) == KNOWN["drill_groups"]
    corrected = [
        g for g in groups
        if g.contextual_parent_section_id != g.syntactic_parent_section_id
    ]  # fmt: skip
    assert len(corrected) == KNOWN["misparented_drill_groups"]
    assert result.stats["unassigned_in_group_range"] == 0
    assert result.stats["ambiguous_members"] == 0
    lunge = next(
        c
        for c in result.chunks
        if c.heading_path == ("Conditioning Drills", "1. TURN AND LUNGE")
    )
    assert lunge.contextual_heading_path == (
        "Conditioning Drills", CD2, "1. TURN AND LUNGE",
    )  # fmt: skip
    assert f"{CD2}\n\n#### **1. TURN AND LUNGE**" in lunge.embedding_text
    assert "DRILL AND CEREMONY" not in {g.title for g in groups}

    # The file round-trips, verifies against its source, and the source is
    # unchanged.
    loaded = load_contextual_json(output)
    assert loaded == result
    verify_contextual_against_source(loaded, chunked_path)
    assert hashlib.sha256(chunked_path.read_bytes()).hexdigest() == before
