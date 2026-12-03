"""Integration: checkpoint validation on a real publication (opt-in, AFT-005).

    AFT_SAMPLE_PDF="../data/raw/ATP 7-22.02.pdf" uv run pytest -m integration

Uses the session-scoped extraction from conftest.py.
"""

import time
from pathlib import Path

import pytest

from backend.ingestion import (
    ExtractionResult,
    enrich,
    load_enriched_json,
    load_extraction_json,
    save_enriched_json,
    save_extraction_json,
    validate_checkpoint,
)

pytestmark = [pytest.mark.integration, pytest.mark.slow]

MAX_LOAD_SECONDS = 2.0


def test_real_extraction_checkpoint_round_trip(
    sample_extraction: ExtractionResult, tmp_path: Path
) -> None:
    first = save_extraction_json(sample_extraction, tmp_path / "doc.json")

    started = time.perf_counter()
    loaded = load_extraction_json(first)
    elapsed = time.perf_counter() - started

    assert loaded == sample_extraction
    assert save_extraction_json(loaded, tmp_path / "again.json").read_bytes() == (
        first.read_bytes()
    )
    assert elapsed < MAX_LOAD_SECONDS, f"load took {elapsed:.2f} s"


def test_real_enriched_checkpoint_round_trip(
    sample_extraction: ExtractionResult, sample_pdf: Path, tmp_path: Path
) -> None:
    enriched = enrich(sample_extraction, sample_pdf)
    first = save_enriched_json(enriched, tmp_path / "doc.enriched.json")

    started = time.perf_counter()
    loaded = load_enriched_json(first)
    elapsed = time.perf_counter() - started

    assert loaded == enriched
    assert loaded.extraction.pages == sample_extraction.pages  # Markdown untouched
    assert save_enriched_json(loaded, tmp_path / "again.json").read_bytes() == (
        first.read_bytes()
    )
    assert elapsed < MAX_LOAD_SECONDS, f"load took {elapsed:.2f} s"


def test_real_checkpoints_validate_quickly(
    sample_extraction: ExtractionResult, sample_pdf: Path
) -> None:
    for data in (
        sample_extraction.to_dict(),
        enrich(sample_extraction, sample_pdf).to_dict(),
    ):
        started = time.perf_counter()
        validate_checkpoint(data)
        assert time.perf_counter() - started < MAX_LOAD_SECONDS
