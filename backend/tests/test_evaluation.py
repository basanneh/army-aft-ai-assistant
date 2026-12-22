"""Retrieval evaluation (AFT-015 step 3): metrics, evidence mapping and the
harness, on a small synthetic document whose expected values are computed by
hand. No database, model or golden dataset file is used."""

from __future__ import annotations

import copy
import json

import pytest

from backend.evaluation.golden import validate_golden_dataset
from backend.evaluation.harness import Ranking, build_report, evaluate, render_markdown
from backend.evaluation.mapping import (
    CollectionChunk,
    CollectionCompatibilityError,
    CollectionInfo,
    check_identity,
    map_evidence,
)
from backend.evaluation.metrics import (
    EvaluationInputError,
    Interval,
    RankedChunk,
    aggregate,
    evaluate_query,
    union,
)
from backend.evaluation.splits import check_split_separation
from backend.retrieval import RetrievalError

pytestmark = pytest.mark.unit

EDITION = "drill-doc@2020-01-01"
SOURCE = ("drill-doc", EDITION)
PDF = "b" * 64
# Word offsets: alpha 0-5, bravo 6-11, charlie 12-19, delta 20-25, echo 26-30,
# foxtrot 31-38 | golf 0-4, hotel 5-10, india 11-16 | mike 0-4, oscar 5-10, papa 11-15
PAGES = {
    1: "alpha bravo charlie delta echo foxtrot",
    2: "golf hotel india",
    3: "mike oscar papa",
}


def seg(page: int, start: int, end: int) -> dict:
    return {
        "page_number": page,
        "printed_page": None,
        "start": start,
        "end": end,
        "text": PAGES[page][start:end],
    }


def alt(*segments: dict) -> dict:
    return {"edition_id": EDITION, "segments": list(segments)}


def req(rid: str, relevance: str, *alternatives: dict) -> dict:
    return {
        "requirement_id": rid,
        "label": rid,
        "relevance": relevance,
        "alternatives": list(alternatives),
    }


def query(qid: str, evidence: list[dict], split: str = "development") -> dict:
    return {
        "query_id": qid,
        "query": f"question {qid}?",
        "category": "direct-exercise",
        "difficulty": "easy",
        "split": split,
        "evidence": evidence,
        "review": {
            "status": "draft",
            "labeled_by": "claude",
            "reviewed_by": None,
            "reviewed_on": None,
        },
    }


# q1: r1 essential "bravo charlie delta" [6:25) p1; r2 essential "hotel" (p2) or
# "oscar" (p3); r3 supporting "foxtrot" [31:38) p1.
Q1 = query(
    "q-1",
    [
        req("r1", "essential", alt(seg(1, 6, 25))),
        req("r2", "essential", alt(seg(2, 5, 10)), alt(seg(3, 5, 10))),
        req("r3", "supporting", alt(seg(1, 31, 38))),
    ],
)


def dataset(*queries: dict, split: str = "development"):
    data = {
        "schema_version": "aft-015-golden/1",
        "dataset_id": "synthetic-eval",
        "description": "Synthetic evaluation data.",
        "sources": [
            {
                "document_id": "drill-doc",
                "edition_id": EDITION,
                "publication_number": "TEST 1",
                "source_pdf_sha256": PDF,
                "total_pages": 3,
                "text_basis": {
                    "checkpoint": "cleaned",
                    "schema_version": "2.2",
                    "cleaning_rules_version": "1",
                    "sha256": "a" * 64,
                },
            }
        ],
        "queries": [copy.deepcopy(q) | {"split": split} for q in (queries or (Q1,))],
    }
    return validate_golden_dataset(data)


def chunk(cid: str, *spans: tuple[int, int, int]) -> CollectionChunk:
    text = "\n\n".join(PAGES[p][s:e] for p, s, e in spans)
    return CollectionChunk(
        cid, 0, True, text, tuple(Interval(p, s, e) for p, s, e in spans)
    )


CHUNKS = {
    "cA": chunk("cA", (1, 0, 12)),  # alpha bravo_       -> r1 [6:12)
    "cB": chunk("cB", (1, 12, 38)),  # charlie..foxtrot  -> r1 [12:25), r3
    "cC": chunk("cC", (1, 6, 20)),  # overlaps cA and cB -> r1 [6:20)
    "cD": chunk("cD", (2, 0, 16)),  # golf hotel india   -> r2 alternative 1
    "cE": chunk("cE", (3, 0, 15)),  # mike oscar papa    -> r2 alternative 2
    "cF": chunk("cF", (1, 26, 38)),  # echo foxtrot      -> r3 only
    "cX": chunk("cX", (2, 11, 16)),  # india             -> nothing
    "cX2": chunk("cX2", (3, 11, 15)),  # papa            -> nothing
    "cX3": chunk("cX3", (2, 0, 4)),  # golf              -> nothing
}


def ranked(*ids: str, edition: str = EDITION) -> tuple[RankedChunk, ...]:
    return tuple(
        RankedChunk(rank, cid, "drill-doc", edition, CHUNKS[cid].spans)
        for rank, cid in enumerate(ids, start=1)
    )


def metrics(*ids: str, k: int, **kwargs):
    q = dataset().queries[0]
    return evaluate_query(q, ranked(*ids, **kwargs), k=k, source=SOURCE)


# --- metrics ---------------------------------------------------------------------


def test_complete_evidence_across_chunks_and_requirements():
    m = metrics("cA", "cB", "cD", k=3)
    assert (m.precision, m.hit, m.reciprocal_rank) == (1, 1, 1)
    assert (m.requirement_recall, m.requirement_satisfaction) == (1, 1)
    assert m.evidence_complete and m.essential_coverage == 1
    assert m.supporting_coverage == 1
    r1, r2, _ = m.requirements
    assert r1.satisfied_at_rank == 2  # needs both cA and cB
    assert r2.satisfied_at_rank == 3


def test_overlapping_chunks_are_not_double_counted():
    m = metrics("cA", "cC", k=2)
    r1 = m.requirements[0]
    assert r1.coverage == pytest.approx(14 / 19)  # union [6:20) of [6:25)
    assert not r1.satisfied and not m.evidence_complete
    # Touched but not fully covered: recall counts it, satisfaction does not,
    # and coverage lies in between (r2 untouched: 0).
    assert m.requirement_recall == 0.5 and m.requirement_satisfaction == 0
    assert m.essential_coverage == pytest.approx((14 / 19 + 0) / 2)
    assert union([Interval(1, 0, 12), Interval(1, 6, 20)]) == {1: [(0, 20)]}


def test_any_alternative_satisfies_and_partial_evidence_is_not_complete():
    m = metrics("cE", k=1)
    assert m.requirements[1].satisfied and m.requirements[1].satisfied_at_rank == 1
    assert (m.precision, m.requirement_recall, m.essential_coverage) == (1, 0.5, 0.5)
    assert m.requirement_satisfaction == 0.5 and not m.evidence_complete


def test_supporting_evidence_is_neither_relevant_nor_required():
    m = metrics("cF", k=1)
    assert m.precision == 0 and m.supporting_only_retrieved == 1
    assert m.supporting_coverage == 1 and not m.evidence_complete
    complete_without_support = metrics("cA", "cC", "cB", "cD", k=4)
    assert complete_without_support.evidence_complete


def test_precision_divides_by_k_and_rank_metrics():
    m = metrics("cX", "cD", k=5)
    assert m.returned == 2 and m.precision == pytest.approx(1 / 5)
    assert m.first_relevant_rank == 2 and m.reciprocal_rank == 0.5


def test_empty_ranking_scores_zero_without_attribution():
    m = metrics(k=5)
    assert (m.precision, m.hit, m.reciprocal_rank) == (0, 0, 0)
    assert (m.requirement_recall, m.requirement_satisfaction) == (0, 0)
    assert m.essential_coverage == 0 and m.attribution is None
    assert not m.evidence_complete


def test_attribution_counts_wrong_editions():
    q = dataset().queries[0]
    good = ranked("cA")[0]
    bad = RankedChunk(2, "cB", "drill-doc", "drill-doc@1999-01-01", CHUNKS["cB"].spans)
    assert evaluate_query(q, (good, bad), k=2, source=SOURCE).attribution == 0.5


@pytest.mark.parametrize(
    "ranking",
    [
        lambda: (ranked("cA", "cB")[1],),  # rank 2 at position 1
        lambda: ranked("cA") + (RankedChunk(2, "cA", "drill-doc", EDITION, ()),),
    ],
    ids=["rank order", "duplicate chunk"],
)
def test_malformed_rankings_are_rejected(ranking):
    with pytest.raises(EvaluationInputError):
        evaluate_query(dataset().queries[0], ranking(), k=5, source=SOURCE)


@pytest.mark.parametrize("k", [0, -1, True, 2.0])
def test_invalid_k_is_rejected(k):
    with pytest.raises(EvaluationInputError, match="K must be"):
        metrics("cA", k=k)


def test_invalid_intervals_are_rejected():
    with pytest.raises(EvaluationInputError):
        Interval(1, 5, 5)


def test_aggregation_is_a_macro_average():
    a, b = metrics("cA", "cB", "cD", k=3), metrics("cX", k=3)
    agg = aggregate([a, b])
    assert agg["queries"] == 2 and agg["precision"] == pytest.approx((1 + 0) / 2)
    assert agg["mrr"] == pytest.approx(0.5) and agg["evidence_complete"] == 0.5
    assert agg["queries_with_results"] == 2
    with pytest.raises(EvaluationInputError):
        aggregate([])
    with pytest.raises(EvaluationInputError, match="different K"):
        aggregate([a, metrics("cA", k=2)])


# --- mapping -------------------------------------------------------------------------


def collection(**changes) -> CollectionInfo:
    fields = {
        "chunk_set_id": 1,
        "edition_id": EDITION,
        "document_id": "drill-doc",
        "source_pdf_sha256": PDF,
        "total_pages": 3,
        "chunking_config_id": "c" * 32,
        "chunking_rules_version": "1",
        "chunking_config": {"strategy": "recursive"},
        "contextual_rules_version": "1",
        "embedding_text_template": "t",
        "checkpoint_sha256": "d" * 64,
        "chunked_source_sha256": "e" * 64,
        "verification": "chunked-source",
        "space_fingerprint": "f" * 64,
        "chunk_count": len(CHUNKS),
    }
    return CollectionInfo(**{**fields, **changes})


def test_evidence_maps_to_overlapping_eligible_chunks():
    mapped = map_evidence(dataset(), collection(), list(CHUNKS.values()))
    r1, r2, r3 = mapped.requirements["q-1"]
    assert r1.alternatives[0].chunk_ids == ("cA", "cB", "cC")
    assert [a.chunk_ids for a in r2.alternatives] == [("cD",), ("cE",)]
    assert r3.alternatives[0].chunk_ids == ("cB", "cF")
    assert r1.resolved and r2.resolved and not mapped.unresolved
    assert mapped.text_checks > 0


def test_multi_page_chunks_map_through_the_page_separator():
    spanning = chunk("cP", (1, 31, 38), (2, 0, 10))  # "foxtrot\n\ngolf hotel"
    trailing = CollectionChunk(
        "cT", 1, True, spanning.text + "\n\n", spanning.spans
    )  # a trailing separator is allowed
    for c in (spanning, trailing):
        mapped = map_evidence(dataset(), collection(), [c])
        assert mapped.requirements["q-1"][1].alternatives[0].coverable


def test_evidence_not_coverable_by_eligible_chunks_is_unresolved():
    ineligible = CollectionChunk(**{**_fields(CHUNKS["cE"]), "eligible": False})
    chunks = [CHUNKS["cA"], CHUNKS["cB"], ineligible]
    mapped = map_evidence(dataset(), collection(), chunks)
    assert mapped.unresolved == {"q-1": ("r2",)}


def _fields(c: CollectionChunk) -> dict:
    return {s: getattr(c, s) for s in CollectionChunk.__slots__}


@pytest.mark.parametrize(
    "text",
    ["alpha bravX ", "alpha bravo"],
    ids=["different text", "length does not match the spans"],
)
def test_chunk_text_must_agree_with_the_golden_text(text):
    tampered = CollectionChunk(**{**_fields(CHUNKS["cA"]), "text": text})
    with pytest.raises(CollectionCompatibilityError) as raised:
        map_evidence(dataset(), collection(), [tampered])
    assert "bravX" not in str(raised.value)  # no document text in errors


def test_identity_mismatches_are_listed():
    with pytest.raises(CollectionCompatibilityError) as raised:
        check_identity(dataset(), collection(source_pdf_sha256="0" * 64, total_pages=9))
    assert "source_pdf_sha256" in str(raised.value) and "total_pages" in str(
        raised.value
    )
    with pytest.raises(CollectionCompatibilityError, match="no source for edition"):
        check_identity(dataset(), collection(edition_id="drill-doc@1999-01-01"))


# --- harness ---------------------------------------------------------------------------


def ranker(rankings: dict[str, list[str]], *, fail: set[str] = frozenset(), flip=False):
    def rank(text: str, top_k: int) -> Ranking:
        qid = text.removeprefix("question ").removesuffix("?")
        if qid in fail:
            raise RetrievalError("database error OperationalError (SQLSTATE 08006)")
        ids = rankings[qid][:top_k]
        if flip and top_k > 2:
            ids = list(reversed(ids))
        return Ranking(
            ranked(*ids), {"encoding_ms": 1.0, "database_ms": 2.0, "total_ms": 3.0}
        )

    return rank


def harness_dataset():
    qs = [
        copy.deepcopy(Q1) | {"query_id": f"q-{n}", "query": f"question q-{n}?"}
        for n in range(1, 6)
    ]
    return dataset(*qs)


def run(rankings, **kwargs):
    data = harness_dataset()
    chunks = kwargs.pop("chunks", list(CHUNKS.values()))
    mapped = map_evidence(data, collection(), chunks)
    return (
        data,
        mapped,
        evaluate(data, ranker(rankings, **kwargs), mapped, k=2, depth=4),
    )


RANKINGS = {
    "q-1": ["cA", "cB", "cD", "cX"],  # incomplete in top 2, complete in top 4
    "q-2": ["cE", "cA", "cX", "cX2"],  # partial in top 2 and in top 4
    "q-3": ["cX", "cF", "cA", "cX2"],  # none in top 2; partial (not complete) at 4
    "q-4": ["cC", "cE", "cB", "cX"],  # partial at 2, complete at depth
    "q-5": ["cA", "cB"],
}


def test_failures_are_classified():
    _, _, result = run(RANKINGS, fail={"q-5"})
    classes = {o.query_id: o.classification for o in result.outcomes}
    assert classes == {
        "q-1": "ranking_miss",
        "q-2": "partial",
        "q-3": "no_relevant_evidence_in_top_k",
        "q-4": "ranking_miss",
        "q-5": "retrieval_error",
    }
    failed = next(o for o in result.outcomes if o.query_id == "q-5")
    assert failed.metrics is None and "OperationalError" in failed.error
    q2 = next(o for o in result.outcomes if o.query_id == "q-2")
    assert q2.unsatisfied_essential_at_k == ("r1",) and q2.retrieved == ("cE", "cA")
    assert q2.not_coverable_in_collection == ()


def test_complete_and_missing_evidence_classes():
    chunks = [c for cid, c in CHUNKS.items() if cid not in ("cD", "cE")]
    _, _, missing = run(RANKINGS, chunks=chunks)
    assert {o.classification for o in missing.outcomes} == {
        "evidence_missing_from_collection"
    }
    assert {o.not_coverable_in_collection for o in missing.outcomes} == {("r2",)}
    assert {o.unsatisfied_essential_at_k for o in missing.outcomes} == {()}
    complete = {qid: ["cA", "cB", "cD", "cX"] for qid in RANKINGS}
    data = harness_dataset()
    mapped = map_evidence(data, collection(), list(CHUNKS.values()))
    result = evaluate(data, ranker(complete), mapped, k=3, depth=4)
    assert {o.classification for o in result.outcomes} == {"complete"}


def test_inconsistent_top_k_between_runs_is_a_failure():
    _, _, result = run(RANKINGS, flip=True)
    assert {o.classification for o in result.outcomes} == {"retrieval_error"}
    assert "non-deterministic" in result.outcomes[0].error


def test_holdout_and_invalid_depth_are_refused():
    holdout = dataset(split="holdout")
    mapped = map_evidence(holdout, collection(), list(CHUNKS.values()))
    with pytest.raises(EvaluationInputError, match="holdout"):
        evaluate(holdout, ranker(RANKINGS), mapped)
    data = dataset()
    with pytest.raises(EvaluationInputError, match="K <= depth"):
        evaluate(
            data,
            ranker(RANKINGS),
            map_evidence(data, collection(), list(CHUNKS.values())),
            k=5,
            depth=4,
        )


def test_report_has_metrics_and_classes_but_no_chunk_text():
    data, mapped, result = run(RANKINGS, fail={"q-5"})
    report = build_report(
        result, dataset=data, dataset_sha256="0" * 64, evidence=mapped,
        provenance=None, model={"model_id": "fake"},
    )  # fmt: skip
    text = json.dumps(report)
    assert report["aggregate"]["queries"] == 4  # the failed query is not scored
    assert report["classes"]["retrieval_error"]["queries"] == ["q-5"]
    assert set(report["by_difficulty"]) == {"easy"}
    assert "charlie delta" not in text and "not verified" in text
    markdown = render_markdown(report)
    assert "| ranking_miss | 2 |" in markdown and "no generated answer" in markdown


@pytest.mark.parametrize(
    "argv",
    [["run", "--split", "holdout"], ["run", "--final-holdout"]],
    ids=["holdout without confirmation", "confirmation without holdout"],
)
def test_cli_holdout_needs_both_flags_before_any_work(argv, monkeypatch):
    def no_work(*_args, **_kwargs):
        raise AssertionError("nothing may load before the flags are checked")

    monkeypatch.setattr("backend.evaluation.__main__.load_holdout", no_work)
    monkeypatch.setattr("backend.evaluation.__main__.load_development", no_work)
    from backend.evaluation.__main__ import main

    with pytest.raises(SystemExit) as raised:
        main(argv)
    assert raised.value.code == 2


# --- report metadata (C1) -----------------------------------------------------------


@pytest.mark.parametrize(
    ("split", "story", "stage", "sample"),
    [
        (
            "development",
            "AFT-015 development evaluation",
            "development",
            "1 development",
        ),
        ("holdout", "AFT-015 final holdout evaluation", "final-holdout", "1 holdout"),
    ],
)
def test_report_metadata_comes_from_the_dataset(split, story, stage, sample):
    data = dataset(split=split)
    mapped = map_evidence(data, collection(), list(CHUNKS.values()))
    result = evaluate(
        data, ranker(RANKINGS), mapped, k=2, depth=4, allow_holdout=split == "holdout"
    )
    report = build_report(result, dataset=data, dataset_sha256="0" * 64,
                          evidence=mapped, provenance=None, model={})  # fmt: skip
    assert (report["story"], report["evaluation_stage"]) == (story, stage)
    assert any(item.startswith(sample) for item in report["limitations"])
    assert not any("30 development" in item for item in report["limitations"])
    assert story in render_markdown(report)


# --- CLI execution paths (C2, C3, C5, C6, C7), all mocked -------------------------------

import contextlib  # noqa: E402
import types  # noqa: E402

import psycopg  # noqa: E402

from backend.evaluation import __main__ as cli  # noqa: E402

SECRET = "password=hunter2 host=db.internal"


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Replace every external step of ``_run`` and record the call order."""
    events: list[str] = []
    state = types.SimpleNamespace(events=events, fingerprint=cli.LOCKED_SPACE_FINGERPRINT,
                                  connect_error=None, evaluate_kwargs=None, out=tmp_path / "out")  # fmt: skip
    dev = dataset(split="development")
    hold = dataset(split="holdout")

    def record(name, value=None):
        def call(*args, **kwargs):
            events.append(name)
            return value

        return call

    monkeypatch.setattr(
        cli, "load_development", record("load_development", (dev, "d" * 64))
    )
    monkeypatch.setattr(cli, "load_holdout", record("load_holdout", (hold, "h" * 64)))
    monkeypatch.setattr(cli, "check_split_separation", record("check_split_separation"))

    def load_model(*args, **kwargs):
        events.append("load_model")
        space = types.SimpleNamespace(model_id="m", revision="r", dimensions=384, seq_len=512,
                                      document_input="i", normalization_version="1")  # fmt: skip
        return types.SimpleNamespace(fingerprint=state.fingerprint, space=space)

    monkeypatch.setattr(cli.EmbeddingService, "load", load_model)
    monkeypatch.setattr(cli, "SemanticRetriever", lambda service: object())

    class Conn:
        def __setattr__(self, name, value):
            if state.connect_error is not None:
                raise state.connect_error
            object.__setattr__(self, name, value)

    @contextlib.contextmanager
    def connect():
        events.append("connect")
        yield Conn()

    monkeypatch.setattr(cli, "connect", connect)
    monkeypatch.setattr(cli, "resolve_collection", record("resolve", collection()))
    monkeypatch.setattr(cli, "check_identity", lambda d, c: d.sources[0])
    monkeypatch.setattr(cli, "load_chunks", lambda conn, cid: [])
    monkeypatch.setattr(cli, "map_evidence", record("map_evidence", object()))
    monkeypatch.setattr(cli, "semantic_ranker", lambda *a, **k: None)

    def fake_evaluate(*args, **kwargs):
        events.append("evaluate")
        state.evaluate_kwargs = kwargs
        return object()

    monkeypatch.setattr(cli, "evaluate", fake_evaluate)
    monkeypatch.setattr(
        cli,
        "build_report",
        lambda *a, **k: {"classes": {"retrieval_error": {"count": 0},
                                     "evidence_missing_from_collection": {"count": 0}}},
    )  # fmt: skip
    monkeypatch.setattr(cli, "render_markdown", lambda report: "# report\n")
    return state


LOCKED = ["--top-k", "10", "--depth", "20"]


def test_cli_default_runs_development_without_holdout(fake):
    assert cli.main(["run", "--out", str(fake.out)]) == 0
    assert "load_holdout" not in fake.events and "load_development" in fake.events
    assert fake.evaluate_kwargs["allow_holdout"] is False
    assert (
        len(list(fake.out.glob("*.json"))) == 1
        and len(list(fake.out.glob("*.md"))) == 1
    )


def test_cli_authorized_holdout_checks_separation_before_the_model(fake):
    argv = [
        "run",
        "--split",
        "holdout",
        "--final-holdout",
        *LOCKED,
        "--out",
        str(fake.out),
    ]
    assert cli.main(argv) == 0
    events = fake.events
    assert events.index("load_development") < events.index("check_split_separation")
    assert events.index("load_holdout") < events.index("check_split_separation")
    assert events.index("check_split_separation") < events.index("load_model")
    assert fake.evaluate_kwargs["allow_holdout"] is True


@pytest.mark.parametrize(
    "extra",
    [[], ["--top-k", "5", "--depth", "20"], [*LOCKED, "--chunk-size", "800"],
     [*LOCKED, "--model", "minilm"], [*LOCKED, "--seq-len", "256"]],
    ids=["default k", "k=5", "chunk size", "model", "seq len"],
)  # fmt: skip
def test_cli_holdout_rejects_unlocked_configuration_before_loading(fake, extra):
    with pytest.raises(SystemExit) as raised:
        cli.main(
            [
                "run",
                "--split",
                "holdout",
                "--final-holdout",
                *extra,
                "--out",
                str(fake.out),
            ]
        )
    assert raised.value.code == 2 and fake.events == []


def test_cli_holdout_rejects_another_embedding_space_before_the_database(fake):
    fake.fingerprint = "0" * 64
    argv = [
        "run",
        "--split",
        "holdout",
        "--final-holdout",
        *LOCKED,
        "--out",
        str(fake.out),
    ]
    assert cli.main(argv) == 1
    assert "connect" not in fake.events and "evaluate" not in fake.events


def test_cli_split_overlap_prevents_model_loading_and_scoring(
    fake, monkeypatch, caplog
):
    # The real check on overlapping splits (same ids, texts and evidence).
    monkeypatch.setattr(cli, "check_split_separation", check_split_separation)
    argv = [
        "run",
        "--split",
        "holdout",
        "--final-holdout",
        *LOCKED,
        "--out",
        str(fake.out),
    ]
    assert cli.main(argv) == 1
    assert "load_model" not in fake.events and "evaluate" not in fake.events
    assert "not separated" in caplog.text


def test_cli_database_errors_exit_1_without_details(fake, caplog):
    fake.connect_error = psycopg.OperationalError(f"connection failed: {SECRET}")
    assert cli.main(["run", "--out", str(fake.out)]) == 1
    assert "OperationalError" in caplog.text and "SQLSTATE" in caplog.text
    assert "hunter2" not in caplog.text and "db.internal" not in caplog.text
    assert "evaluate" not in fake.events


def test_cli_unwritable_output_fails_before_any_work(fake, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    assert cli.main(["run", "--out", str(blocker / "reports")]) == 1
    assert fake.events == []


def test_cli_report_write_failure_leaves_no_partial_report(fake, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cli, "write_json_atomic", fail)
    assert cli.main(["run", "--out", str(fake.out)]) == 1
    assert fake.events.count("evaluate") == 1  # not rerun
    assert list(fake.out.iterdir()) == []  # no Markdown without its JSON
