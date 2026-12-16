"""Opt-in real-model tests for the AFT-011 embedding service.

Skipped unless ``AFT_EMBEDDING_MODELS=1``, the ``embeddings`` dependency group
is installed and the pinned models are already in the local Hugging Face
cache: everything runs offline and nothing is downloaded.

Two kinds of comparison, kept apart because they prove different things:

* **Historical regression** against results the AFT-010 code produced before
  AFT-011 existed. ``fixtures/aft010_quick_matrix_baseline.json`` (committed;
  identifiers, ranks, metrics and hashes, no text or vectors) holds the
  quick-matrix results of runs r03, r04 and r07, extracted from the AFT-010
  report. It is never regenerated from the code under test. Retrieval
  (top-5 chunk ids, identity and evidence ranks, metrics) is always checked
  against it, for the AFT-010 runner and for the production service.
  Vectors are checked against the saved AFT-010 ``.npy`` files only when
  they exist (they are git-ignored) and their SHA-256 equals the hash in the
  fixture; otherwise that test is skipped and says the vectors were **not**
  verified. It never falls back to comparing the service with itself.
* **Consistency** with the AFT-010 runner run now. The runner shares the
  model specs, loader, normalization and token counting that moved into
  ``backend.embeddings``, so this cannot detect a regression in that shared
  code; the historical tests above can.

Tolerance: float32 inference is deterministic on one machine for identical
batches, but matrix-multiply kernels and padding can differ in the last bits
when batches are composed differently or libraries change; such differences
are around 1e-7 per component. Any real change of model, input or pooling
moves vectors by far more than 1e-3. The bounds below (max abs difference
1e-5, cosine >= 0.99999) sit between the two.

    AFT_EMBEDDING_MODELS=1 uv run --group embeddings pytest -m integration \\
        tests/test_embedding_service_integration.py
"""

import dataclasses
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
EXPERIMENTS = ROOT / "data/processed/experiments"
BASELINE = Path(__file__).parent / "fixtures" / "aft010_quick_matrix_baseline.json"
QUICK_RUNS = ("r03", "r04", "r07")
# Per-query fields compared with the historical baseline.
PER_QUERY = (
    "id",
    "identity_rank",
    "evidence_rank",
    "evidence_groups_found",
    "evidence_complete",
    "top5_chunk_ids",
    "top5_content_classes",
)
VISIBILITY = (
    "chunk_id",
    "answer_end_token",
    "input_tokens",
    "visible_to_model",
    "retrieved_rank",
)
MAX_ABS = 1e-5
MIN_COSINE = 0.99999
# The real embedding spaces at the pinned revisions, schema
# aft-011-embedding-space/2 (recorded 2026-12-16 with sentence-transformers
# 6.3.0, transformers 5.27.1, tokenizers 0.23.3). A change here means the
# space changed: re-run the AFT-010 comparisons below and re-embed stored
# vectors. Schema 1 values (raw tokenizer serialization, which changed after
# the tokenizer was used; AFT-011 C15) were BGE 512 0221144..., MiniLM 512
# 6e0f8d3... and MiniLM 256 1471836...: a representation change only, the
# vectors are unchanged (see the historical comparisons below).
GOLDEN = {
    (
        "bge-small",
        512,
    ): "d68cd1289ee824165dd5656b94b6583fc34d98c33fd9164b35dd549d081bc972",
    ("minilm", 256): "054a03a83b704bfcc7fb0e77e127f2856f2e04393b53404848ffc001aee4abc9",
    ("minilm", 512): "c52fa6e2574b3d9b64d4cbefc8b191cf58678802304ee5e1ebd9abff56cedc4a",
}
# Canonical tokenizer definition hashes (runtime truncation/padding excluded).
TOKENIZER_SHA256 = {
    "bge-small": "68266fae8d45ed181d5831ceb85b149e223854731506cf0aff27422934feec4d",
    "minilm": "be31104b6f24999221b2d3c998f415a4ed94b29fdf35ac7d72fba1fc7aacd4ce",
}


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
    assert service.fingerprint == GOLDEN[("bge-small", 512)]
    space = service.space.to_dict()
    assert space["pooling"] == {
        "embedding_dimension": 384,
        "include_prompt": True,
        "pooling_mode": "cls",
    }
    assert space["tokenizer_sha256"] == TOKENIZER_SHA256["bge-small"]
    assert space["modules"][-1].endswith(".Normalize")


@pytest.mark.parametrize("key", ["bge-small", "minilm"])
def test_real_tokenizer_fingerprint_is_stable_across_tokenizer_use(key):
    """AFT-011 C15: encoding overwrites the tokenizer's runtime truncation and
    padding state; neither the tokenizer hash nor the fingerprint may follow."""
    _require_models()
    from backend.embeddings import EmbeddingService
    from backend.embeddings.models import MODELS, describe_model, load_model

    spec = MODELS[key]
    loaded = load_model(spec, offline=True)
    model, tokenizer = loaded.model, loaded.model.tokenizer
    fresh = describe_model(model)
    assert fresh.tokenizer_sha256 == loaded.tokenizer_sha256 == TOKENIZER_SHA256[key]
    tokenizer(["count"], add_special_tokens=True, truncation=False)
    model.encode_document(["a document"], prompt="", convert_to_numpy=True)
    model.encode_query("a query", prompt=spec.query_prompt, convert_to_numpy=True)
    model.preprocess(["probe"], prompt="")
    tokenizer(["x"], padding="max_length", max_length=16, truncation=True)
    assert '"max_length":16' in tokenizer.backend_tokenizer.to_str().replace(" ", "")
    assert describe_model(model) == fresh  # runtime state is not the definition
    service = EmbeddingService(loaded)  # a used LoadedModel is accepted
    assert service.fingerprint == GOLDEN[(key, spec.default_seq_len)]
    service.embed_documents(["The rower."])
    service.embed_query("What is the rower?")
    assert EmbeddingService(loaded).fingerprint == service.fingerprint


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


@pytest.fixture(scope="module")
def baseline():
    return json.loads(BASELINE.read_text())


@pytest.fixture(scope="module")
def checkpoint(baseline):
    _require_models()
    if not CHECKPOINT.is_file():
        pytest.skip(f"contextual checkpoint not found: {CHECKPOINT}")
    from backend.embedding_experiments.runner import load_checkpoint

    cp = load_checkpoint(CHECKPOINT)
    if cp.sha256 != baseline["runs"]["r07"]["checkpoint_sha256"]:
        pytest.skip(
            "the contextual checkpoint is not the one AFT-010 used: historical "
            "regression NOT verified"
        )
    return cp


@pytest.fixture(scope="module")
def quick_matrix(checkpoint):
    """The AFT-010 runner's quick matrix (r03, r04, r07), run now."""
    from backend.embedding_experiments.config import MATRICES
    from backend.embedding_experiments.runner import run_experiments

    runs = MATRICES["quick"]
    assert tuple(r.run_id for r in runs) == QUICK_RUNS
    report, vectors = run_experiments(
        [checkpoint.path], runs, offline=True, query_repeats=1, rank_repeats=1
    )
    return {r["config"]["run_id"]: r for r in report["runs"]}, vectors, report


def _historical_vectors(baseline, run_id: str) -> np.ndarray | None:
    """The saved AFT-010 vectors, only if they are exactly the baseline's."""
    path = EXPERIMENTS / f"aft-010.report.{run_id}.npy"
    if not path.is_file():
        return None
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != (baseline["runs"][run_id]["vectors_sha256"])
    ):
        return None
    return np.load(path, allow_pickle=False)


def _per_query(rows) -> list[dict]:
    return [
        {
            **{k: row[k] for k in PER_QUERY},
            "answer_visibility": [
                {k: v[k] for k in VISIBILITY} for v in row["answer_visibility"]
            ],
        }
        for row in rows
    ]


def test_baseline_fixture_is_the_historical_aft010_result(baseline):
    assert baseline["schema"] == "aft-011-aft010-baseline/1"
    assert sorted(baseline["runs"]) == list(QUICK_RUNS)
    assert baseline["runs"]["r07"]["model"] == R07_MODEL_SIGNATURE
    assert baseline["source"]["generated_at"] == "2026-12-13T16:25:16-0500"
    report = EXPERIMENTS / "aft-010.report.json"
    if report.is_file():  # git-ignored; when present it must be the source
        digest = hashlib.sha256(report.read_bytes()).hexdigest()
        assert digest == baseline["source"]["report_sha256"]


def test_missing_or_altered_historical_vectors_are_never_used(
    tmp_path, monkeypatch, baseline
):
    """No silent self-comparison: only the exact baseline file is a reference."""
    monkeypatch.setattr(sys.modules[__name__], "EXPERIMENTS", tmp_path)
    assert _historical_vectors(baseline, "r07") is None  # absent
    np.save(tmp_path / "aft-010.report.r07.npy", np.zeros((2, 384), np.float32))
    assert _historical_vectors(baseline, "r07") is None  # not the baseline's


@pytest.mark.parametrize("run_id", QUICK_RUNS)
def test_aft010_runner_reproduces_the_historical_quick_matrix(
    quick_matrix, baseline, run_id
):
    runs, _, report = quick_matrix
    run, expected = runs[run_id], baseline["runs"][run_id]
    assert report["query_set"] == baseline["query_set"]
    assert run["status"] == "ok"
    assert run["config"] == expected["config"]
    assert run["fingerprint"]["model"] == expected["model"]
    for key in ("checkpoint_sha256", "chunk_ids_sha256", "chunks"):
        assert run["fingerprint"][key] == expected[key]
    assert {k: run["truncation"][k] for k in expected["truncation"]} == (
        expected["truncation"]
    )
    retrieval = run["retrieval"]
    assert {k: retrieval[k] for k in expected["metrics"]} == expected["metrics"]
    assert retrieval["contents_interference"] == expected["contents_interference"]
    assert _per_query(retrieval["per_query"]) == expected["per_query"]


@pytest.mark.parametrize("run_id", QUICK_RUNS)
def test_aft010_runner_vectors_match_the_historical_vectors(
    quick_matrix, baseline, run_id
):
    expected = _historical_vectors(baseline, run_id)
    if expected is None:
        pytest.skip(
            f"saved AFT-010 {run_id} vectors absent or not the baseline's: "
            "vector-level historical regression NOT verified"
        )
    _compare(quick_matrix[1][run_id], expected)


SERVICE_RUNS = {"r04": ("minilm", 512), "r07": ("bge-small", 512)}


@pytest.fixture(scope="module")
def service_runs(checkpoint):
    """Production-service document vectors for the non-truncating quick runs."""
    from backend.embeddings import EmbeddingService

    services, vectors = {}, {}
    for run_id, (key, seq_len) in SERVICE_RUNS.items():
        services[run_id] = EmbeddingService.load(key, seq_len=seq_len)
        vectors[run_id] = services[run_id].embed_chunks(checkpoint.document.chunks)
    return services, vectors


@pytest.mark.parametrize("run_id", sorted(SERVICE_RUNS))
def test_service_top5_matches_the_historical_quick_matrix(
    service_runs, checkpoint, baseline, run_id
):
    from backend.embedding_experiments.retrieval import (
        Collection,
        CollectionFingerprint,
        QueryVector,
        ids_fingerprint,
        load_query_set,
        search,
    )
    from backend.embedding_experiments.runner import PACKAGE_QUERY_SET

    service, vectors = service_runs[0][run_id], service_runs[1][run_id]
    expected = baseline["runs"][run_id]
    signature = service.space.model_signature()
    assert dataclasses.asdict(signature) == expected["model"]
    chunks = checkpoint.document.chunks
    collection = Collection(
        fingerprint=CollectionFingerprint(
            model=signature,
            input_mode="normalized",
            normalization_version="1",
            checkpoint_sha256=checkpoint.sha256,
            chunk_ids_sha256=ids_fingerprint(checkpoint.chunk_ids),
            chunks=len(chunks),
        ),
        vectors=vectors,
        chunk_ids=checkpoint.chunk_ids,
        section_ids=tuple(c.section_id for c in chunks),
    )
    queries, _, sha = load_query_set(PACKAGE_QUERY_SET)
    assert sha == baseline["query_set"]["sha256"]
    top5 = {
        q.id: [
            checkpoint.chunk_ids[i]
            for i in search(
                collection, QueryVector(signature, service.embed_query(q.query))
            )
        ]
        for q in queries
    }
    assert top5 == {row["id"]: row["top5_chunk_ids"] for row in expected["per_query"]}


@pytest.mark.parametrize("run_id", sorted(SERVICE_RUNS))
def test_service_vectors_match_the_historical_vectors(service_runs, baseline, run_id):
    expected = _historical_vectors(baseline, run_id)
    if expected is None:
        pytest.skip(
            f"saved AFT-010 {run_id} vectors absent or not the baseline's: "
            "vector-level historical regression NOT verified"
        )
    _compare(service_runs[1][run_id], expected)


def test_service_document_vectors_are_consistent_with_the_aft010_runner(
    service_runs, quick_matrix
):
    # Consistency, not history: both paths share the code in backend.embeddings.
    for run_id in sorted(SERVICE_RUNS):
        _compare(service_runs[1][run_id], quick_matrix[1][run_id])


def test_service_refuses_the_truncating_r03_configuration(checkpoint, baseline):
    """r03 (MiniLM, 256 tokens) truncated 24 chunks; the service rejects them."""
    from backend.embeddings import EmbeddingService, InputTooLongError

    service = EmbeddingService.load("minilm")  # default limit: 256
    assert service.seq_len == baseline["runs"]["r03"]["model"]["seq_len"] == 256
    assert baseline["runs"]["r03"]["truncation"]["oversized_chunks"] == 24
    with pytest.raises(InputTooLongError) as info:
        service.embed_chunks(checkpoint.document.chunks)
    assert info.value.unit == "tokens" and info.value.limit == 256


@pytest.mark.parametrize(("key", "seq_len"), sorted(GOLDEN))
def test_real_fingerprints_for_each_model_and_limit(key, seq_len):
    _require_models()
    from backend.embeddings import EmbeddingService

    default = EmbeddingService.load(key).seq_len
    explicit = EmbeddingService.load(key, seq_len=seq_len)
    assert default == {"bge-small": 512, "minilm": 256}[key]
    assert explicit.fingerprint == GOLDEN[(key, seq_len)]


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
