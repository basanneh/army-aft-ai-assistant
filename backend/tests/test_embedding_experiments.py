"""Unit tests for the AFT-010 embedding experiment runner.

A fake tokenizer (whitespace words + 2 special tokens) and a fake bag-of-words
encoder stand in for real models: nothing is downloaded and no model library
is imported. Synthetic contextual (2.5) documents come from the AFT-009 test
helpers.
"""

import dataclasses
import hashlib
import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_contextual import contextual
from test_segmentation import one_chapter

from backend.embedding_experiments import runner
from backend.embedding_experiments.__main__ import main
from backend.embedding_experiments.config import (
    MODELS,
    ExperimentConfigError,
    RunSpec,
    validate_run,
    validate_spec,
)
from backend.embedding_experiments.inputs import (
    count_tokens,
    normalize_embedding_text,
    prepare_inputs,
    token_stats,
)
from backend.embedding_experiments.retrieval import (
    Collection,
    CollectionFingerprint,
    EmbeddingValidationError,
    EvalQuery,
    IncompatibleEmbeddingsError,
    QuerySetError,
    QueryVector,
    check_labels,
    evidence_coverage,
    first_rank,
    ids_fingerprint,
    is_identity_hit,
    load_query_set,
    metrics,
    search,
    validate_vectors,
)
from backend.ingestion import save_contextual_json
from backend.ingestion.pdf_extractor import InvalidExtractionFileError

DIM = MODELS["minilm"].dimensions
MARKDOWN = (
    "## Drills\n\n"
    "# 1. TURN AND LUNGE\n\n"
    "The turn and lunge starts in the straddle stance. On count 1 turn left and lunge.\n\n"
    "# 2. HIGH JUMPER\n\n"
    "The high jumper starts in the forward leaning stance. Swing the arms and jump.\n\n"
    "# 3. LONG EXERCISE\n\n" + " ".join(["word"] * 120)
)
TURN = "chapter-1/1-turn-and-lunge"
JUMPER = "chapter-1/2-high-jumper"


# --- fakes --------------------------------------------------------------------


class FakeTokenizer:
    def __call__(self, texts, *, add_special_tokens, truncation):
        # The runner must count special tokens and must never truncate.
        assert add_special_tokens is True and truncation is False
        return {"input_ids": [[0] * (len(t.split()) + 2) for t in texts]}


def _bag_of_words(text: str) -> np.ndarray:
    vector = np.zeros(DIM, dtype=np.float32)
    for word in text.lower().replace(".", " ").split():
        vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIM] += 1.0
    vector[0] += 1e-3  # never all-zero
    return vector / np.linalg.norm(vector)


class FakeEncoder:
    def __init__(self) -> None:
        self.tokenizer = FakeTokenizer()
        self.max_seq_length = 256
        self.encoded: list[str] = []

    def encode_document(self, texts, *, prompt, **_: Any) -> np.ndarray:
        self.encoded.extend(texts)
        return np.stack([_bag_of_words(prompt + t) for t in texts])

    def encode_query(self, query, *, prompt, **_: Any) -> np.ndarray:
        return _bag_of_words(prompt + query)


def fake_loader(spec, *, offline):
    return runner.LoadedModel(
        spec=spec,
        model=FakeEncoder(),
        tokenizer_name="FakeTokenizer",
        vocab_size=1000,
        do_lower_case=True,
        max_position_embeddings=spec.max_position_embeddings,
        dimensions=spec.dimensions,
        load_seconds=0.01,
    )


# --- fixtures -----------------------------------------------------------------


@pytest.fixture(scope="module")
def document():
    return contextual(one_chapter(MARKDOWN))[1]


def chunk_id(document, section: str, index: int) -> str:
    return [c.chunk_id for c in document.chunks if c.section_id == section][index]


@pytest.fixture
def files(tmp_path, document):
    checkpoint = tmp_path / "doc.contextual.json"
    save_contextual_json(document, checkpoint)
    queries = tmp_path / "queries.json"
    queries.write_text(
        json.dumps(
            {
                "version": "t1",
                "queries": [
                    {
                        "id": "q1",
                        "query": "turn and lunge straddle stance",
                        "category": "direct-exercise",
                        "identity_sections": [TURN],
                        # Two required groups: the steps span both chunks.
                        "evidence_groups": [
                            {
                                "label": "body",
                                "chunk_ids": [chunk_id(document, TURN, -1)],
                            },
                            {
                                "label": "head",
                                "chunk_ids": [chunk_id(document, TURN, 0)],
                            },
                        ],
                    },
                    {
                        "id": "q2",
                        "query": "high jumper forward leaning stance",
                        "category": "instructional-detail",
                        "identity_sections": [JUMPER],
                        "evidence_groups": [
                            {
                                "label": "body",
                                "chunk_ids": [chunk_id(document, JUMPER, -1)],
                            }
                        ],
                        # The answer ends at the end of the chunk text.
                        "answer_end_offsets": {
                            chunk_id(document, JUMPER, -1): len(
                                [c for c in document.chunks if c.section_id == JUMPER][
                                    -1
                                ].text
                            )
                        },
                    },
                    {
                        "id": "q3",
                        "query": "what is the long exercise",
                        "category": "direct-exercise",
                        "identity_sections": ["chapter-1/3-long-exercise"],
                    },
                ],
            }
        )
    )
    return types.SimpleNamespace(checkpoint=checkpoint, queries=queries, tmp=tmp_path)


def run_matrix(files, runs, **kwargs):
    return runner.run_experiments(
        [files.checkpoint],
        runs,
        queries_path=files.queries,
        loader=fake_loader,
        query_repeats=2,
        rank_repeats=2,
        **kwargs,
    )


def spec_run(seq_len=512, mode="normalized", truncation="forbid", model="minilm"):
    return RunSpec("t1", model, seq_len, mode, "recursive", truncation, "test")


# --- inputs and tokens ----------------------------------------------------------


def test_token_counts_include_special_tokens_and_limits_are_reported():
    counts = count_tokens(FakeTokenizer(), ["a b c", "a"])
    assert counts == [5, 3]
    stats = token_stats([5, 3, 10], ["exercise", "contents", "exercise"], [4, 9])
    assert (stats["max"], stats["total"]) == (10, 18)
    assert stats["limits"]["4"] == {
        "oversized": 2,
        "oversized_pct": 66.67,
        "oversized_by_class": {"exercise": 2},
        "discarded_if_truncated": 7,
    }
    assert stats["limits"]["9"]["oversized"] == 1


def test_normalization_touches_only_contents_dot_leaders():
    leader = "Chapter 1 ............ 1-1"
    assert normalize_embedding_text(leader, "contents") == "Chapter 1   1-1"
    assert normalize_embedding_text(leader, "exercise") == leader
    assert normalize_embedding_text("Pause... then lunge", "exercise") == (
        "Pause... then lunge"
    )


def test_inputs_never_change_chunk_records(document):
    before = document.to_dict()
    contents = dataclasses.replace(
        document.chunks[1],
        content_class="contents",
        embedding_text=document.chunks[1].embedding_text + " ....",
    )
    chunks = [document.chunks[0], contents]
    assert prepare_inputs(chunks, "raw") == [c.text for c in chunks]
    assert prepare_inputs(chunks, "contextual") == [c.embedding_text for c in chunks]
    normalized = prepare_inputs(chunks, "normalized")
    assert normalized[0] == chunks[0].embedding_text
    assert not normalized[1].endswith("....")
    assert document.to_dict() == before


# --- configuration ---------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"model": "gpt"},
        {"seq_len": 0},
        {"seq_len": 513},
        {"input_mode": "summary"},
        {"strategy": "semantic"},
        {"truncation": "maybe"},
    ],
)
def test_invalid_run_configurations_are_rejected(change):
    with pytest.raises(ExperimentConfigError):
        validate_run(dataclasses.replace(spec_run(), **change))


def test_unpinned_revision_and_architecture_mismatch_are_rejected():
    with pytest.raises(ExperimentConfigError, match="40-character"):
        validate_spec(dataclasses.replace(MODELS["minilm"], revision="main"))
    with pytest.raises(ExperimentConfigError, match="expected"):
        runner.check_architecture(MODELS["minilm"], 512, 768)
    assert validate_run(spec_run(seq_len=256)) == []
    assert "exceeds the model's configured default" in validate_run(spec_run())[0]


def test_offline_mode_is_refused_once_the_hub_is_imported_online(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    online = types.SimpleNamespace(
        constants=types.SimpleNamespace(HF_HUB_OFFLINE=False)
    )
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", online)
    with pytest.raises(RuntimeError, match="after huggingface_hub was imported"):
        runner.apply_offline_mode()
    assert __import__("os").environ["HF_HUB_OFFLINE"] == "1"


# --- vectors and compatibility ------------------------------------------------------


def unit(rows: int, dim: int = DIM) -> np.ndarray:
    vectors = np.random.default_rng(0).normal(size=(rows, dim)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        (unit(3).astype(np.float64), "float32"),
        (unit(2), "shape"),
        (unit(3, DIM - 1), "shape"),
        (np.where(np.eye(3, DIM) > 0, np.nan, unit(3)).astype(np.float32), "NaN"),
        (np.full((3, DIM), np.inf, dtype=np.float32), "NaN or infinite"),
        (unit(3) * 2, "unit length"),
    ],
)
def test_invalid_embeddings_are_rejected(vectors, message):
    with pytest.raises(EmbeddingValidationError, match=message):
        validate_vectors(vectors, 3, DIM)


def make_collection(vectors: np.ndarray, seq_len: int = 512):
    signature = fake_loader(MODELS["minilm"], offline=True).signature(seq_len)
    ids = tuple(f"c{i}" for i in range(len(vectors)))
    fingerprint = CollectionFingerprint(
        signature, "normalized", "1", "sha", ids_fingerprint(ids), len(ids)
    )
    return Collection(fingerprint, vectors, ids, tuple(f"s{i}" for i in ids))


def test_collection_requires_aligned_ids_in_fingerprinted_order():
    collection = make_collection(unit(3))
    with pytest.raises(EmbeddingValidationError, match="order"):
        dataclasses.replace(collection, chunk_ids=("c1", "c0", "c2"))
    with pytest.raises(EmbeddingValidationError, match="aligned"):
        dataclasses.replace(collection, section_ids=("s0",))


def test_search_ranks_by_cosine_with_stable_ties_and_checks_query():
    vectors = np.zeros((4, DIM), dtype=np.float32)
    vectors[[0, 1, 2, 3], [5, 7, 7, 9]] = 1.0  # rows 1 and 2 tie
    collection = make_collection(vectors)
    query = np.zeros(DIM, dtype=np.float32)
    query[7] = 1.0
    signature = collection.fingerprint.model
    assert search(collection, QueryVector(signature, query), k=3)[:2] == [1, 2]

    with pytest.raises(IncompatibleEmbeddingsError):
        search(
            collection, QueryVector(dataclasses.replace(signature, seq_len=256), query)
        )
    with pytest.raises(IncompatibleEmbeddingsError):
        other = dataclasses.replace(signature, query_prompt="Represent: ")
        search(collection, QueryVector(other, query))
    with pytest.raises(EmbeddingValidationError):
        QueryVector(signature, query.reshape(1, -1))
    with pytest.raises(EmbeddingValidationError):
        QueryVector(signature, query * np.nan)


# --- evaluation ------------------------------------------------------------------


def test_metrics_from_hand_computed_ranks():
    result = metrics([1, 3, None, 2])
    assert result == {
        "queries": 4,
        "hit@1": 0.25,
        "hit@3": 0.75,
        "hit@5": 0.75,
        "mrr@5": round((1 + 1 / 3 + 0 + 1 / 2) / 4, 4),
    }
    assert metrics([])["mrr@5"] is None
    assert first_rank([9, 4, 7], lambda i: i == 7) == 3
    assert first_rank([9, 4], lambda i: i == 7) is None


def test_identity_matches_a_section_and_its_descendants_only():
    assert is_identity_hit("ch/3-high-jumper", ["ch/3-high-jumper"])
    assert is_identity_hit("ch/3-high-jumper/notes", ["ch/3-high-jumper"])
    assert not is_identity_hit("ch/3-high-jumper-modified", ["ch/3-high-jumper"])


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"version": "1", "queries": []}, "empty"),
        ({"version": "1"}, "malformed"),
        (
            {
                "version": "1",
                "queries": [
                    {"id": "a", "query": "x", "category": "c", "identity_sections": []}
                ],
            },
            "identity section",
        ),
        (
            {
                "version": "1",
                "queries": [
                    {
                        "id": "a",
                        "query": "x",
                        "category": "c",
                        "identity_sections": ["s"],
                    },
                    {
                        "id": "a",
                        "query": "y",
                        "category": "c",
                        "identity_sections": ["s"],
                    },
                ],
            },
            "duplicate",
        ),
        (
            {
                "version": "1",
                "queries": [
                    {
                        "id": "a",
                        "query": "x",
                        "category": "c",
                        "identity_sections": ["s"],
                        "evidence_groups": [{"chunk_ids": []}],
                    }
                ],
            },
            "empty evidence group",
        ),
        (
            {
                "version": "1",
                "queries": [
                    {
                        "id": "a",
                        "query": "x",
                        "category": "c",
                        "identity_sections": ["s"],
                        "answer_end_offsets": {"cfg:z": 3},
                    }
                ],
            },
            "offsets",
        ),
    ],
)
def test_invalid_query_sets_are_rejected(tmp_path, payload, message):
    path = tmp_path / "q.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(QuerySetError, match=message):
        load_query_set(path)


def test_labels_must_exist_in_the_checkpoint(files, document):
    queries, _, _ = load_query_set(files.queries)
    sections = {c.section_id for c in document.chunks}
    chars = {c.chunk_id: len(c.text) for c in document.chunks}
    config = document.chunks[0].chunk_id.split(":")[0]
    check_labels(queries, sections, chars, config)
    with pytest.raises(QuerySetError, match="section"):
        check_labels(queries, sections - {TURN}, chars, config)
    missing = {k: v for k, v in chars.items() if k != chunk_id(document, TURN, -1)}
    with pytest.raises(QuerySetError, match="chunk"):
        check_labels(queries, sections, missing, config)
    shorter = {
        k: (1 if k == chunk_id(document, JUMPER, -1) else v) for k, v in chars.items()
    }
    with pytest.raises(QuerySetError, match="offset"):
        check_labels(queries, sections, shorter, config)
    # Labels of another chunking configuration are not checked here.
    check_labels(queries, sections, {}, "another-config")


def test_evidence_groups_are_all_required_and_alternatives_suffice():
    query = EvalQuery(
        "q",
        "x",
        "c",
        ("s",),
        evidence_groups=(("cfg:a", "cfg:b", "other:a"), ("cfg:c",)),
    )
    groups = query.groups_for("cfg")
    assert groups == (frozenset({"cfg:a", "cfg:b"}), frozenset({"cfg:c"}))
    assert evidence_coverage(["cfg:b", "cfg:z"], groups) == (1, 2)  # incomplete
    assert evidence_coverage(["cfg:a", "cfg:c"], groups) == (2, 2)  # complete
    assert query.groups_for("missing") == ()


def test_packaged_query_set_is_well_formed():
    queries, version, _ = load_query_set(runner.PACKAGE_QUERY_SET)
    assert version == "1" and len(queries) == 10
    assert all(q.evidence_chunk_ids for q in queries)
    by_id = {q.id: q for q in queries}
    assert len(by_id["q01"].evidence_groups) == 2  # instructions span two chunks
    assert len(by_id["q02"].evidence_groups) == 1  # alternative sources
    assert set(by_id["q09"].answer_end_offsets) <= set(by_id["q09"].evidence_chunk_ids)


# --- runs ----------------------------------------------------------------------


def test_oversized_inputs_block_a_forbid_run_and_are_reported_when_allowed(
    files, document
):
    before = files.checkpoint.read_bytes()
    forbid = spec_run(seq_len=20, mode="contextual")
    allow = dataclasses.replace(forbid, run_id="t2", truncation="allow")
    report, vectors = run_matrix(files, [forbid, allow])
    blocked, truncated = report["runs"]

    assert blocked["status"] == "blocked" and "t1" not in vectors
    assert blocked["truncation"]["applied"] is False
    assert blocked["truncation"]["oversized_chunks"] > 0
    assert truncated["status"] == "ok" and truncated["truncation"]["applied"] is True
    assert truncated["truncation"]["chunks"] == blocked["truncation"]["chunks"]
    assert all(c["discarded"] > 0 for c in truncated["truncation"]["chunks"])
    # Every chunk was still encoded, in order: nothing is dropped.
    assert vectors["t2"].shape == (len(document.chunks), DIM)
    assert files.checkpoint.read_bytes() == before


def test_retrieval_separates_identity_from_answer_evidence(files):
    report, _ = run_matrix(files, [spec_run()])
    retrieval = report["runs"][0]["retrieval"]
    by_id = {q["id"]: q for q in retrieval["per_query"]}
    assert by_id["q1"]["identity_rank"] == 1
    assert by_id["q3"]["evidence_labelled"] is False
    assert retrieval["answer_evidence"]["queries"] == 2
    assert retrieval["answer_evidence"]["unlabelled_queries"] == 1
    assert retrieval["exercise_identity"]["queries"] == 3
    fingerprint = report["runs"][0]["fingerprint"]
    assert fingerprint["model"]["revision"] == MODELS["minilm"].revision
    assert fingerprint["normalization_version"] == "1"
    assert by_id["q1"]["evidence_groups_required"] == 2
    assert by_id["q1"]["evidence_complete"] == (
        by_id["q1"]["evidence_groups_found"] == 2
    )
    assert retrieval["evidence_completeness"]["multi_group_queries"] == 1
    assert retrieval["contents_interference"]["queries_with_contents_in_top5"] == 0


def test_answer_cut_from_the_input_is_reported_but_stays_relevant(files):
    wide = spec_run(seq_len=512)
    narrow = RunSpec("t2", "minilm", 12, "contextual", "recursive", "allow", "test")
    report, _ = run_matrix(files, [wide, narrow])
    visibility = {
        r["config"]["run_id"]: next(
            q for q in r["retrieval"]["per_query"] if q["id"] == "q2"
        )
        for r in report["runs"]
    }
    seen, cut = visibility["t1"], visibility["t2"]
    assert seen["answer_visibility"][0]["visible_to_model"] is True
    assert cut["answer_visibility"][0]["visible_to_model"] is False
    assert cut["answer_visibility"][0]["answer_end_token"] > 12
    # Retrieval of the full original chunk still counts as answer evidence.
    rank = cut["answer_visibility"][0]["retrieved_rank"]
    assert rank is not None and cut["evidence_rank"] == rank


def _without_volatile(report: dict[str, Any]) -> dict[str, Any]:
    report = json.loads(json.dumps(report))
    report.pop("environment")
    for model in report["models"].values():
        model.pop("load_seconds")
    for run in report["runs"]:
        run.pop("performance", None)
    return report


def test_report_is_reproducible_and_contains_no_source_text(files, document):
    runs = [spec_run(), spec_run(model="bge-small")]
    runs[1] = dataclasses.replace(runs[1], run_id="t2")
    first, _ = run_matrix(files, runs)
    second, _ = run_matrix(files, runs)
    assert _without_volatile(first) == _without_volatile(second)
    dumped = json.dumps(first)
    for chunk in document.chunks:
        assert chunk.text.strip() not in dumped or len(chunk.text.strip()) < 12
    assert "straddle stance" not in dumped


# --- CLI and outputs -------------------------------------------------------------


def cli(files, *extra: str) -> int:
    return main(
        [
            "run",
            "--checkpoint",
            str(files.checkpoint),
            "--queries",
            str(files.queries),
            "--runs",
            "r04",
            "--query-repeats",
            "1",
            *extra,
        ],
        loader=fake_loader,
    )


def test_cli_writes_report_summary_and_embeddings_with_protection(files):
    out = files.tmp / "exp" / "report.json"
    assert cli(files, "--output", str(out), "--save-embeddings") == 0
    report = json.loads(out.read_text())
    assert report["schema_version"] == runner.REPORT_SCHEMA_VERSION
    assert [r["status"] for r in report["runs"]] == ["ok"]
    assert (
        "# AFT-010 Embedding Experiment Summary" in out.with_suffix(".md").read_text()
    )
    vectors = np.load(out.with_name("report.r04.npy"), allow_pickle=False)
    assert vectors.shape == tuple(report["runs"][0]["embeddings"]["shape"])

    assert cli(files, "--output", str(out)) == 1  # exists, no --overwrite
    assert cli(files, "--output", str(out), "--overwrite", "--save-embeddings") == 0


@pytest.mark.parametrize("target", ["checkpoint", "unrelated-json", "unrelated-md"])
def test_cli_never_replaces_inputs_or_unrelated_files(files, target):
    if target == "checkpoint":
        out = files.checkpoint
    else:
        out = files.tmp / "other.json"
        victim = out if target == "unrelated-json" else out.with_suffix(".md")
        victim.write_text('{"schema_version": "2.5"}')
    victim = out if target != "unrelated-md" else out.with_suffix(".md")
    before = victim.read_bytes()
    assert cli(files, "--output", str(out), "--overwrite") == 1
    assert victim.read_bytes() == before


def test_cli_rejects_bad_arguments_and_invalid_checkpoints(files, caplog):
    out = files.tmp / "r.json"
    assert cli(files, "--output", str(out), "--runs", "r99") == 2
    with pytest.raises(SystemExit) as exit_info:
        main(["run", "--output", str(out)])
    assert exit_info.value.code == 2

    data = json.loads(files.checkpoint.read_text())
    data["chunks"][0]["embedding_text"] += " tampered"
    files.checkpoint.write_text(json.dumps(data))
    assert cli(files, "--output", str(out)) == 1
    with pytest.raises(InvalidExtractionFileError):
        runner.load_checkpoint(files.checkpoint)
    files.checkpoint.write_text("not json")
    assert cli(files, "--output", str(out)) == 1
    assert not out.exists()
    assert "tampered" not in caplog.text


def test_runs_without_a_checkpoint_for_their_strategy_are_skipped(files):
    fixed = dataclasses.replace(spec_run(), strategy="fixed")
    report, _ = run_matrix(files, [fixed])
    assert report["runs"][0]["status"] == "skipped"


def test_tokens_only_needs_no_query_set(files):
    report, vectors = runner.run_experiments(
        [files.checkpoint],
        [spec_run()],
        queries_path=Path("/nonexistent"),
        loader=fake_loader,
        encode=False,
    )
    assert report["query_set"] is None and vectors == {}
    assert report["runs"][0]["status"] == "not-run"
    savings = [t for t in report["token_analysis"] if "normalization_savings" in t]
    assert savings[0]["normalization_savings"]["saved"] == 0  # no contents chunks
