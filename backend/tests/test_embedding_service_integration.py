"""Opt-in real-model tests for the AFT-011 embedding service.

Skipped unless ``AFT_EMBEDDING_MODELS=1``, the ``embeddings`` dependency group
is installed and the pinned models are already in the local Hugging Face
cache: everything runs offline and nothing is downloaded.

The AFT-010 regression compares production vectors with the pinned AFT-010
reference configuration (run r07: BGE Small, 512 tokens, normalized
contextual input, recursive chunking):

* documents: the saved r07 vectors (``data/processed/experiments/
  aft-010.report.r07.npy``, git-ignored) when they exist and match the
  report's manifest; otherwise fresh vectors from the AFT-010 runner's own
  encode path;
* queries: the 10 evaluation queries through the AFT-010 runner's encode path.

Tolerance: float32 inference is deterministic on one machine for identical
batches, but matrix-multiply kernels and padding can differ in the last bits
when batches are composed differently or libraries change; such differences
are around 1e-7 per component. Any real change of model, input or pooling
moves vectors by far more than 1e-3. The bounds below (max abs difference
1e-5, cosine >= 0.99999) sit between the two.

    AFT_EMBEDDING_MODELS=1 uv run --group embeddings pytest -m integration \\
        tests/test_embedding_service_integration.py
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_embedding_service import R07_MODEL_SIGNATURE

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = Path(
    os.environ.get(
        "AFT_CONTEXTUAL_CHECKPOINT",
        ROOT / "data/processed/atp-7-22-02.recursive-1000.contextual.json",
    )
)
REPORT = ROOT / "data/processed/experiments/aft-010.report.json"
R07_VECTORS = ROOT / "data/processed/experiments/aft-010.report.r07.npy"
MAX_ABS = 1e-5
MIN_COSINE = 0.99999
# The real embedding spaces at the pinned revisions (recorded 2026-12-15 with
# sentence-transformers 6.3.0, transformers 5.27.1, tokenizers 0.23.3). A
# change here means the space changed: re-run the AFT-010 comparison below and
# re-embed stored vectors.
GOLDEN = {
    "bge-small": "022114462fd67bc9fbb6b61d2cf2f08235c25c04f04f269daf9732024c947912",
    "minilm": "6e0f8d38fb4914078da94ed4205275a63d97578ac83b8162b33fc2fa06a6bf35",
}
BGE_TOKENIZER_SHA256 = (
    "0d1764e0999486aeb7852c49ce3bacbd28b16b3297394bd98ceb9afbe4202208"
)


def _require_models() -> None:
    if os.environ.get("AFT_EMBEDDING_MODELS") != "1":
        pytest.skip("set AFT_EMBEDDING_MODELS=1 to run the real-model tests")
    pytest.importorskip("sentence_transformers")


@pytest.fixture(scope="module")
def service():
    _require_models()
    from backend.embeddings import EmbeddingService

    return EmbeddingService.load()  # offline by default


@pytest.fixture(scope="module")
def reference():
    """An independently loaded model, used the way the AFT-010 runner uses it."""
    _require_models()
    from backend.embeddings.models import MODELS, load_model

    loaded = load_model(MODELS["bge-small"], offline=True)
    loaded.model.max_seq_length = 512
    return loaded


def _compare(actual: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    max_abs = float(np.abs(actual - expected).max())
    min_cos = float((actual * expected).sum(axis=1).min())
    print(f"max abs difference {max_abs:.3e}, minimum cosine {min_cos:.9f}")
    assert max_abs <= MAX_ABS and min_cos >= MIN_COSINE
    return max_abs, min_cos


def test_real_vectors_are_valid_and_the_space_is_the_recorded_one(service):
    texts = [
        "The rower exercise strengthens the core.",
        "Push-ups build upper-body strength.",
        "The recovery drill improves flexibility.",
    ]
    batch = service.embed_documents(texts)
    assert batch.shape == (3, 384) and batch.dtype == np.float32
    assert np.allclose(np.linalg.norm(batch, axis=1), 1.0, atol=1e-5)
    singles = np.stack([service.embed_document(t) for t in texts])
    _compare(batch, singles)  # batching and ordering do not change vectors
    assert service.fingerprint == GOLDEN["bge-small"]
    space = service.space.to_dict()
    assert space["pooling"] == {
        "embedding_dimension": 384,
        "include_prompt": True,
        "pooling_mode": "cls",
    }
    assert space["tokenizer_sha256"] == BGE_TOKENIZER_SHA256
    assert space["modules"][-1].endswith(".Normalize")


def test_real_query_instruction_is_applied_exactly_once(service, reference):
    from backend.embeddings.models import MODELS

    query = "What exercise improves flexibility?"
    instruction = MODELS["bge-small"].query_prompt
    vector = service.embed_query(query)

    def encode(text: str) -> np.ndarray:
        return reference.model.encode_document(
            [text], prompt="", normalize_embeddings=True, convert_to_numpy=True
        )

    _compare(vector[None, :], encode(instruction + query))
    twice = encode(instruction + instruction + query)[0]
    bare = encode(query)[0]
    assert float(vector @ twice) < MIN_COSINE and float(vector @ bare) < MIN_COSINE


def test_real_token_budget_boundary(service):
    from backend.embeddings import InputTooLongError

    exact = " ".join(["drill"] * 510)  # + [CLS] and [SEP] = 512 tokens
    assert service.count_tokens(exact) == 512
    service.embed_documents([exact])
    with pytest.raises(InputTooLongError):
        service.embed_documents([exact + " drill"])
    room = 512 - service.count_tokens("", kind="query")
    query = " ".join(["drill"] * room)
    assert service.count_tokens(query, kind="query") == 512
    service.embed_query(query)
    with pytest.raises(InputTooLongError):
        service.embed_query(query + " drill")


def test_document_vectors_match_the_aft010_reference(service, reference):
    if not CHECKPOINT.is_file():
        pytest.skip(f"contextual checkpoint not found: {CHECKPOINT}")
    from backend.embedding_experiments.inputs import prepare_inputs
    from backend.embedding_experiments.runner import load_checkpoint

    checkpoint = load_checkpoint(CHECKPOINT)
    chunks = checkpoint.document.chunks
    expected = None
    if REPORT.is_file() and R07_VECTORS.is_file():
        report = json.loads(REPORT.read_text())
        r07 = next(r for r in report["runs"] if r["config"]["run_id"] == "r07")
        entry = next(
            e for e in report["artifacts"]["embeddings"] if e["run_id"] == "r07"
        )
        if (
            r07["fingerprint"]["checkpoint_sha256"] == checkpoint.sha256
            and entry["sha256"] == hashlib.sha256(R07_VECTORS.read_bytes()).hexdigest()
        ):
            assert r07["fingerprint"]["model"] == R07_MODEL_SIGNATURE
            expected = np.load(R07_VECTORS, allow_pickle=False)
            print("reference: saved AFT-010 r07 vectors")
    if expected is None:  # regenerate with the AFT-010 runner's encode path
        print("reference: regenerated with the AFT-010 runner encode path")
        expected = reference.model.encode_document(
            prepare_inputs(chunks, "normalized"),
            prompt="",
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    actual = service.embed_chunks(chunks)
    _compare(actual, expected)


def test_query_vectors_match_the_aft010_reference(service, reference):
    from backend.embedding_experiments.retrieval import load_query_set
    from backend.embedding_experiments.runner import PACKAGE_QUERY_SET

    queries, _, _ = load_query_set(PACKAGE_QUERY_SET)
    prompt = reference.spec.query_prompt
    expected = np.stack(
        [
            reference.model.encode_query(
                q.query, prompt=prompt, normalize_embeddings=True, convert_to_numpy=True
            )
            for q in queries
        ]
    )
    actual = np.stack([service.embed_query(q.query) for q in queries])
    assert len(queries) == 10
    _compare(actual, expected)


def test_offline_load_from_an_empty_cache_fails_without_downloading(tmp_path):
    _require_models()
    env = {
        **os.environ,
        "HF_HOME": str(tmp_path / "hf"),
        "HF_HUB_CACHE": str(tmp_path / "hf" / "hub"),
        "HF_HUB_OFFLINE": "1",
    }
    code = (
        "from backend.embeddings import EmbeddingService, ModelLoadError\n"
        "try:\n"
        "    EmbeddingService.load()\n"
        "except ModelLoadError as e:\n"
        "    print(e)\n"
        "    raise SystemExit(3)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 3, result.stderr[-2000:]
    assert "offline" in result.stdout and "README" in result.stdout
    assert str(tmp_path) not in result.stdout  # no cache paths in the message
    assert not any((tmp_path / "hf").rglob("*.safetensors"))  # nothing downloaded
