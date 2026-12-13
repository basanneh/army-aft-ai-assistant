"""Opt-in real-model smoke test for the AFT-010 experiment runner.

Skipped unless ``AFT_EMBEDDING_MODELS=1``, the ``embeddings`` dependency
group is installed, and both pinned models are already in the local Hugging
Face cache: the test runs offline and never downloads anything. It uses the
real recursive contextual checkpoint (``AFT_CONTEXTUAL_CHECKPOINT``, default
``data/processed/atp-7-22-02.recursive-1000.contextual.json``).

    AFT_EMBEDDING_MODELS=1 uv run --group embeddings pytest -m integration \\
        tests/test_embedding_experiments_integration.py
"""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.integration

CHECKPOINT = Path(
    os.environ.get(
        "AFT_CONTEXTUAL_CHECKPOINT",
        Path(__file__).resolve().parents[2]
        / "data/processed/atp-7-22-02.recursive-1000.contextual.json",
    )
)


@pytest.fixture(scope="module")
def quick_run():
    if os.environ.get("AFT_EMBEDDING_MODELS") != "1":
        pytest.skip("set AFT_EMBEDDING_MODELS=1 to run the real-model smoke test")
    if not CHECKPOINT.is_file():
        pytest.skip(f"contextual checkpoint not found: {CHECKPOINT}")
    from backend.embedding_experiments import runner

    runner.apply_offline_mode()  # before sentence-transformers is imported
    pytest.importorskip("sentence_transformers")
    from backend.embedding_experiments.config import MATRICES

    before = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    report, vectors = runner.run_experiments(
        [CHECKPOINT], MATRICES["quick"], offline=True, query_repeats=3, rank_repeats=5
    )
    return report, vectors, before


def test_quick_matrix_runs_offline_with_valid_embeddings(quick_run):
    report, vectors, before = quick_run
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == before
    assert report["inputs"][0]["sha256"] == before
    statuses = {r["config"]["run_id"]: r["status"] for r in report["runs"]}
    assert statuses == {"r03": "ok", "r04": "ok", "r07": "ok"}
    chunks = report["inputs"][0]["chunks"]
    for run_id, array in vectors.items():
        assert array.shape == (chunks, 384), run_id
        assert array.dtype == np.float32
        assert np.isfinite(array).all()
        assert np.allclose(np.linalg.norm(array, axis=1), 1.0, atol=1e-5)


def test_truncation_is_only_applied_where_allowed(quick_run):
    report, _, _ = quick_run
    runs = {r["config"]["run_id"]: r for r in report["runs"]}
    assert runs["r03"]["truncation"]["applied"] is True  # MiniLM 256
    assert runs["r04"]["truncation"]["oversized_chunks"] == 0
    assert runs["r07"]["truncation"]["oversized_chunks"] == 0


def test_pinned_models_are_the_ones_loaded(quick_run):
    report, _, _ = quick_run
    from backend.embedding_experiments.config import MODELS

    for key, model in report["models"].items():
        assert model["revision"] == MODELS[key].revision
        assert model["dimensions"] == 384
        assert model["max_position_embeddings"] == 512
    assert report["environment"]["hf_hub_offline"] is True
    assert report["environment"]["torch"]["cuda_build"] is None


def test_answer_visibility_is_determined_with_the_real_tokenizers(quick_run):
    report, _, _ = quick_run
    for run in report["runs"]:
        counts = run["retrieval"]["answer_visibility"]
        assert counts["checked"] > 0, run["config"]["run_id"]
        assert counts["unknown"] == 0, run["config"]["run_id"]
