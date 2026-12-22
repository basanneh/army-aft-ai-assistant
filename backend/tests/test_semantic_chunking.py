"""Experimental semantic chunking (AFT-015 step 5 pilot), with the fake
bag-of-words encoder: deterministic boundaries, exact tiling of sections,
span integrity, token budget, oversized and blank units, and the unchanged
production chunking path."""

from __future__ import annotations

import pytest
from embedding_fakes import FAKE_CONFIG, RecordingEncoder
from test_chunking import RECURSIVE
from test_chunking import SOURCE as CHUNK_SOURCE
from test_segmentation import chapter_page, seg
from test_vector_ingestion import service

from backend.embeddings.inputs import document_input
from backend.evaluation.semantic_chunking import (
    SemanticChunker,
    SemanticChunkingConfig,
    semantic_document,
)
from backend.ingestion import chunk_document
from backend.ingestion.chunking import save_chunked_json
from backend.ingestion.chunking_strategies import config_id
from backend.ingestion.schema import SchemaValidationError

pytestmark = pytest.mark.unit

ALPHA = "alpha bravo charlie delta echo foxtrot golf hotel india juliet. "
ZULU = "zulu yankee xray whiskey victor uniform tango sierra romeo quebec. "
TEXT = (
    "### Conditioning Drills\n\n"
    + (ALPHA * 4).strip() + "\n\n"
    + (ALPHA * 3).strip() + "\n\n"
    + (ZULU * 4).strip() + "\n\n"
    + (ZULU * 3).strip() + "\n\n"
    + "#### 1. LONG\n\n" + " ".join(["word"] * 300)
)  # fmt: skip
CONFIG = SemanticChunkingConfig(max_chars=600, min_chars=100, boundary_percentile=50.0)


def fake_service(seq_len: int = 512):
    return service(
        "bge-small", model=RecordingEncoder(**FAKE_CONFIG["bge-small"]), seq_len=seq_len
    )


def build(
    text: str = TEXT, config: SemanticChunkingConfig = CONFIG, seq_len: int = 512
):
    segmented = seg([chapter_page(5, 1, text)])
    contextual, plan = semantic_document(
        segmented, "a" * 64, fake_service(seq_len), config
    )
    return segmented, contextual, plan


def test_boundaries_and_ids_are_deterministic():
    _, first, plan = build()
    _, second, _ = build()
    assert [(c.chunk_id, c.start, c.end) for c in first.chunks] == [
        (c.chunk_id, c.start, c.end) for c in second.chunks
    ]
    assert plan.units > 0 and 0.0 <= plan.threshold <= 2.0
    assert all(CONFIG.config_id in c.chunk_id for c in first.chunks)


def test_chunks_tile_each_section_exactly_and_never_cross_sections():
    segmented, contextual, _ = build()
    for section in segmented.sections:
        chunks = [c for c in contextual.chunks if c.section_id == section.section_id]
        if not section.markdown.strip():
            assert not chunks
            continue
        assert "".join(c.text for c in chunks) == section.markdown
        assert [c.start for c in chunks[1:]] == [c.end for c in chunks[:-1]]


def test_source_spans_match_the_chunk_text():
    _, contextual, _ = build()
    for chunk in contextual.chunks:
        assert sum(s.end - s.start for s in chunk.source_spans) == len(chunk.text)


def test_semantic_boundary_separates_topics():
    segmented, contextual, _ = build()
    drills = [
        c for c in contextual.chunks if c.section_id.endswith("conditioning-drills")
    ]
    assert len(drills) >= 2
    # No chunk mixes the alpha paragraphs with the zulu paragraphs.
    assert not any("alpha" in c.text and "zulu" in c.text for c in drills)


def test_oversized_units_are_split_and_never_exceed_max_chars():
    _, contextual, _ = build()
    assert max(len(c.text) for c in contextual.chunks) <= CONFIG.max_chars


def test_token_budget_is_respected_including_context():
    _, contextual, _ = build(seq_len=128)
    svc = fake_service(128)
    assert all(svc.count_tokens(document_input(c)) <= 128 for c in contextual.chunks)


def test_blank_units_tile_and_never_force_a_boundary():
    # Normalized cleaned pages have no blank paragraphs, but units must still
    # tile any text, and a blank unit gets distance 0 (it joins a neighbour).
    chunker = SemanticChunker(fake_service(), CONFIG)
    text = (ALPHA * 3).strip() + "\n\n \n\n" + (ALPHA * 3).strip()
    units = chunker.unit_ranges(text, "")
    assert "".join(text[s:e] for s, e in units) == text
    assert any(not text[s:e].strip() for s, e in units)


def test_unit_ranges_tile_the_text():
    svc = fake_service()
    chunker = SemanticChunker(svc, CONFIG)
    text = (ALPHA * 20) + "\n\n" + ZULU
    units = chunker.unit_ranges(text, "")
    assert units[0][0] == 0 and units[-1][1] == len(text)
    assert all(a[1] == b[0] for a, b in zip(units, units[1:], strict=False))
    assert all(e - s <= CONFIG.max_chars for s, e in units)


def test_the_production_chunking_path_is_unchanged_by_the_hook():
    segmented = seg([chapter_page(5, 1, TEXT)])
    default = chunk_document(segmented, CHUNK_SOURCE, RECURSIVE)
    explicit = chunk_document(
        segmented, CHUNK_SOURCE, RECURSIVE, ranges=None, identifier=None
    )
    assert default == explicit


# --- the experiment hook keeps the production guarantees --------------------------


def _whole(section, text):
    return [(0, len(text))]


@pytest.mark.parametrize(
    "ranges",
    [
        lambda section, text: [(0, len(text) - 1)],  # gap at the end
        lambda section, text: [(0, 10), (5, len(text))],  # overlap
        lambda section, text: [(0, 0), (0, len(text))],  # empty range
    ],
    ids=["gap", "overlap", "empty"],
)
def test_hook_ranges_must_tile_each_section(ranges):
    segmented = seg([chapter_page(5, 1, TEXT)])
    with pytest.raises(ValueError, match="tile the section"):
        chunk_document(
            segmented, CHUNK_SOURCE, RECURSIVE, ranges=ranges, identifier="c" * 32
        )


def test_hook_identifier_rules():
    segmented = seg([chapter_page(5, 1, TEXT)])
    production_id = config_id(RECURSIVE.to_dict())
    for identifier in (None, "short", production_id):
        with pytest.raises(ValueError, match="identifier"):
            chunk_document(
                segmented, CHUNK_SOURCE, RECURSIVE, ranges=_whole, identifier=identifier
            )
    with pytest.raises(ValueError, match="only allowed with custom ranges"):
        chunk_document(segmented, CHUNK_SOURCE, RECURSIVE, identifier="c" * 32)


def test_hook_output_cannot_be_saved_as_a_production_checkpoint(tmp_path):
    segmented = seg([chapter_page(5, 1, TEXT)])
    experimental = chunk_document(
        segmented, CHUNK_SOURCE, RECURSIVE, ranges=_whole, identifier="c" * 32
    )
    path = tmp_path / "experimental.chunked.json"
    # The schema checks ids and lengths against the stored configuration.
    with pytest.raises(SchemaValidationError, match="does not match config_id"):
        save_chunked_json(experimental, path)
    assert not path.exists()
