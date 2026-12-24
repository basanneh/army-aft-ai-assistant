"""Lexical and hybrid retrieval without a database (AFT-016, C1/C3/C4).

Request validation, constant parameterized SQL, connection preconditions,
error sanitization, hybrid orchestration (one encoding, one transaction,
identical filters, no fallback), fusion of stored rows, and the harness with
lexical rankings shorter than K. Real SQL is covered by
``test_hybrid_retrieval_integration.py``.
"""

from __future__ import annotations

import contextlib
import json
import logging
from pathlib import Path

import psycopg
import pytest
from embedding_fakes import FAKE_CONFIG, RecordingEncoder
from test_evaluation import RANKINGS, run
from test_semantic_retrieval import fake_connection
from test_vector_ingestion import never_connect, service

from backend.retrieval import (
    HybridRequest,
    HybridRetriever,
    IncompatibleEmbeddingSpaceError,
    InvalidRetrievalRequestError,
    LexicalRequest,
    LexicalRetriever,
    RetrievalCollection,
    RetrievalDatabaseError,
    RetrievalError,
    RetrievalRequest,
    SemanticRetriever,
)
from backend.retrieval import hybrid as hybrid_module
from backend.retrieval.lexical import LEXICAL_SEARCH_SQL, lexical_parameters

pytestmark = pytest.mark.unit

FP = "a" * 64
SECRET = "SECRET-ROW-CONTENT-7731"


def lexical(**changes) -> LexicalRequest:
    return LexicalRequest(**{"query": "turn and lunge", "chunk_set_id": 1, **changes})


def hybrid(**changes) -> HybridRequest:
    fields = {"query": "turn and lunge", "chunk_set_id": 1, "space_fingerprint": FP}
    return HybridRequest(**{**fields, **changes})


INVALID_COMMON = [
    {"query": ""},
    {"query": " \n\t "},
    {"query": b"rower"},
    {"query": None},
    {"query": "x" * 1001},
    {"query": "rower\x00"},
    {"top_k": 0},
    {"top_k": 101},
    {"top_k": True},
    {"top_k": 5.0},
    {"chunk_set_id": 0},
    {"chunk_set_id": True},
    {"chapter": 0},
    {"chapter": False},
    {"chapter": 2**31},
    {"content_class": "exercises"},
]


@pytest.mark.parametrize("changes", INVALID_COMMON)
def test_invalid_lexical_requests_are_rejected(changes):
    with pytest.raises(InvalidRetrievalRequestError) as raised:
        lexical(**changes)
    assert "x" * 50 not in str(raised.value)  # the query is never echoed


@pytest.mark.parametrize(
    "changes",
    [
        *INVALID_COMMON,
        {"space_fingerprint": FP[:12]},
        {"candidate_k": 0},
        {"candidate_k": 101},
        {"candidate_k": True},
        {"top_k": 21},  # exceeds candidate_k = 20
        {"top_k": 5, "candidate_k": 4},
        {"rank_constant": 0},
        {"rank_constant": True},
        {"rank_constant": 60.0},
    ],
)
def test_invalid_hybrid_requests_are_rejected(changes):
    with pytest.raises(InvalidRetrievalRequestError):
        hybrid(**changes)


def test_defaults_and_bounds():
    assert (lexical().top_k, lexical(query="x" * 1000).top_k) == (5, 5)
    h = hybrid()
    assert (h.top_k, h.candidate_k, h.rank_constant) == (10, 20, 60)
    assert hybrid(top_k=100, candidate_k=100).top_k == 100
    # Semantic defaults are unchanged by AFT-016.
    assert RetrievalRequest(query="q", chunk_set_id=1, space_fingerprint=FP).top_k == 5


def test_lexical_sql_is_constant_english_full_text_search_with_bound_values():
    sql = " ".join(LEXICAL_SEARCH_SQL.split())
    assert "plainto_tsquery('english'::regconfig, %(query)s)" in sql
    assert "ts_rank_cd(c.search_vector, q.tsq)" in sql
    assert "c.search_vector @@ q.tsq" in sql
    assert "c.chunk_set_id = %(chunk_set_id)s AND c.eligible" in sql
    assert "ORDER BY lexical_score DESC, c.ordinal ASC" in sql
    params = lexical_parameters(lexical(query=f"{SECRET}'; DROP TABLE x; --"))
    assert set(params) == {"query", "chunk_set_id", "chapter", "content_class", "top_k"}
    assert SECRET not in LEXICAL_SEARCH_SQL  # the value is bound, never formatted


def test_lexical_busy_connection_is_refused():
    conn = fake_connection(status=psycopg.pq.TransactionStatus.INTRANS)
    with pytest.raises(RetrievalError, match="idle"):
        LexicalRetriever(connect=never_connect).search(lexical(), conn=conn)


def test_lexical_database_errors_are_sanitized():
    error = psycopg.errors.UndefinedColumn(f"column search_vector: {SECRET}")
    with pytest.raises(RetrievalDatabaseError) as raised:
        LexicalRetriever(connect=never_connect).search(
            lexical(), conn=fake_connection(error=error)
        )
    assert SECRET not in str(raised.value) and "UndefinedColumn" in str(raised.value)
    assert raised.value.__cause__ is None


# --- hybrid orchestration ------------------------------------------------------------


def hybrid_retriever():
    encoder = RecordingEncoder(**FAKE_CONFIG["bge-small"])
    svc = service("bge-small", model=encoder, seq_len=512)
    retriever = HybridRetriever(
        SemanticRetriever(svc, connect=never_connect),
        LexicalRetriever(connect=never_connect),
        connect=never_connect,
    )
    return retriever, svc, encoder


COLLECTION = RetrievalCollection(
    chunk_set_id=1,
    edition_id="atp-7-22-02@2020-10-01",
    document_id="atp-7-22-02",
    publication_number="ATP 7-22.02",
    title=None,
    publication_date=None,
    verification="chunked-source",
    pdf_fingerprint_verified=True,
    space_fingerprint=FP,
    model_id="fake",
    eligible_chunks=3,
)


def row(chunk_id: str, ordinal: int, **extra) -> dict:
    return {
        "chunk_id": chunk_id,
        "ordinal": ordinal,
        "section_id": "s",
        "text": f"text of {chunk_id}",
        "text_sha256": "f" * 64,
        "pages": [70],
        "page_labels_json": json.dumps([{"page_number": 70, "label": "5-6"}]),
        "source_spans_json": json.dumps([{"page_number": 70, "start": 0, "end": 9}]),
        "chapter_number": 5,
        "chapter_title": "Drills",
        "heading_path": ["Drills"],
        "contextual_heading_path": ["Drills"],
        "content_class": "exercise",
        "region": "body",
        "drill_group_id": None,
        "heading_only": False,
        "damaged": False,
        **extra,
    }


@pytest.fixture
def recorded(monkeypatch):
    """Replace the two in-transaction searches; record cursor and requests."""
    calls: list[tuple[str, object, object]] = []
    state = {"semantic": [], "lexical": [], "lexical_error": None, "transactions": 0}

    @contextlib.contextmanager
    def transaction(conn):
        state["transactions"] += 1
        yield object()  # the cursor: one object per transaction

    def semantic_rows(cur, request, query_vector, fingerprint):
        calls.append(("semantic", cur, request))
        return COLLECTION, state["semantic"]

    def search_rows(cur, request):
        calls.append(("lexical", cur, request))
        if state["lexical_error"] is not None:
            raise state["lexical_error"]
        return state["lexical"]

    monkeypatch.setattr(hybrid_module, "read_only_transaction", transaction)
    monkeypatch.setattr(hybrid_module, "semantic_rows", semantic_rows)
    monkeypatch.setattr(hybrid_module, "search_rows", search_rows)
    return calls, state


def test_hybrid_encodes_once_and_searches_both_methods_in_one_transaction(recorded):
    calls, state = recorded
    retriever, svc, encoder = hybrid_retriever()
    state["semantic"] = [row("a", 1, distance=0.1), row("b", 2, distance=0.2)]
    state["lexical"] = [row("c", 3, lexical_score=0.5), row("a", 1, lexical_score=0.4)]
    request = hybrid(
        space_fingerprint=svc.fingerprint, chapter=5, content_class="exercise"
    )

    response = retriever.search(request, conn=fake_connection())

    assert len(encoder.calls) == 1
    assert state["transactions"] == 1
    (_, cur_s, sem), (_, cur_l, lex) = calls
    assert cur_s is cur_l  # one transaction, one snapshot
    for name in ("query", "chunk_set_id", "chapter", "content_class"):
        assert getattr(sem, name) == getattr(lex, name) == getattr(request, name)
    assert sem.top_k == lex.top_k == request.candidate_k
    assert sem.space_fingerprint == svc.fingerprint

    assert [r.source.chunk_id for r in response.results] == ["a", "c", "b"]
    top = response.results[0]
    assert (top.semantic_rank, top.lexical_rank) == (1, 2)
    assert top.rrf_score == 1 / 61 + 1 / 62
    assert top.semantic_similarity == pytest.approx(0.9)
    assert top.lexical_score == 0.4
    c = response.results[1]
    assert (c.semantic_rank, c.semantic_similarity, c.lexical_rank) == (None, None, 1)
    assert top.source.edition_id == COLLECTION.edition_id
    assert top.source.page_labels[0].label == "5-6"
    assert (response.semantic_candidates, response.lexical_candidates) == (2, 2)


def test_an_empty_lexical_result_is_not_a_failure(recorded):
    _, state = recorded
    retriever, svc, _ = hybrid_retriever()
    state["semantic"] = [row(f"s{i}", i, distance=i / 10) for i in range(1, 4)]
    response = retriever.search(
        hybrid(space_fingerprint=svc.fingerprint, top_k=2), conn=fake_connection()
    )
    assert [r.source.chunk_id for r in response.results] == ["s1", "s2"]
    assert response.lexical_candidates == 0
    assert all(r.lexical_rank is None for r in response.results)


def test_top_k_caps_unique_results(recorded):
    _, state = recorded
    retriever, svc, _ = hybrid_retriever()
    state["semantic"] = [row(f"s{i}", i, distance=0.1) for i in range(1, 6)]
    state["lexical"] = [row(f"x{i}", 10 + i, lexical_score=0.1) for i in range(1, 6)]
    response = retriever.search(
        hybrid(space_fingerprint=svc.fingerprint, top_k=4, candidate_k=5),
        conn=fake_connection(),
    )
    ids = [r.source.chunk_id for r in response.results]
    assert len(ids) == len(set(ids)) == 4
    assert [r.rank for r in response.results] == [1, 2, 3, 4]


def test_a_lexical_failure_is_raised_with_no_semantic_fallback(recorded):
    _, state = recorded
    retriever, svc, _ = hybrid_retriever()
    state["semantic"] = [row("a", 1, distance=0.1)]
    state["lexical_error"] = RetrievalDatabaseError("database error QueryCanceled")
    with pytest.raises(RetrievalDatabaseError):
        retriever.search(
            hybrid(space_fingerprint=svc.fingerprint), conn=fake_connection()
        )


def test_hybrid_space_mismatch_and_busy_connection_fail_before_encoding(recorded):
    calls, _ = recorded
    retriever, svc, encoder = hybrid_retriever()
    with pytest.raises(IncompatibleEmbeddingSpaceError):
        retriever.search(hybrid(), conn=fake_connection())  # FP is not the service's
    busy = fake_connection(status=psycopg.pq.TransactionStatus.INTRANS)
    with pytest.raises(RetrievalError, match="idle"):
        retriever.search(hybrid(space_fingerprint=svc.fingerprint), conn=busy)
    assert encoder.calls == [] and calls == []


def test_hybrid_database_errors_are_sanitized():
    retriever, svc, _ = hybrid_retriever()
    error = psycopg.errors.UndefinedTable(f"relation: {SECRET}")
    with pytest.raises(RetrievalDatabaseError) as raised:
        retriever.search(
            hybrid(space_fingerprint=svc.fingerprint), conn=fake_connection(error=error)
        )
    assert SECRET not in str(raised.value)


def test_hybrid_logs_contain_no_query_or_text(recorded, caplog):
    _, state = recorded
    retriever, svc, _ = hybrid_retriever()
    state["lexical"] = [row("a", 1, lexical_score=0.2, text=SECRET)]
    caplog.set_level(logging.DEBUG)
    retriever.search(
        hybrid(query=f"query {SECRET}", space_fingerprint=svc.fingerprint),
        conn=fake_connection(),
    )
    assert SECRET not in caplog.text and "Hybrid: 1 of top 10" in caplog.text


# --- harness with short lexical rankings (A2) --------------------------------------


def test_fewer_than_k_and_zero_results_are_scored_not_errors():
    rankings = dict(RANKINGS)
    rankings["q-3"] = []  # no lexical match at all
    rankings["q-5"] = ["cA"]  # fewer than K = 2
    _, _, result = run(rankings)
    outcomes = {o.query_id: o for o in result.outcomes}
    empty, short = outcomes["q-3"], outcomes["q-5"]
    assert empty.classification == "no_relevant_evidence_in_top_k"
    assert empty.retrieved == () and empty.metrics.precision == 0.0
    assert empty.metrics.attribution is None  # no ranking to attribute
    assert short.classification != "retrieval_error" and short.retrieved == ("cA",)
    assert short.metrics.precision == 1 / 2  # still divided by K, never padded


# --- comparison CLI helpers (C5/C6, A6) ---------------------------------------------


def test_comparison_refuses_holdout_queries():
    from test_evaluation import dataset

    from backend.evaluation import hybrid_comparison as hc
    from backend.evaluation.metrics import EvaluationInputError

    with pytest.raises(EvaluationInputError, match="development split only"):
        hc.run_comparison(
            dataset(split="holdout"), None, None, semantic=None, lexical=None,
            hybrid=None, classes={}, chunk_tokens={}, chunk_chars={},
        )  # fmt: skip


def test_comparison_lists_improvements_regressions_and_subsets():
    from types import SimpleNamespace

    from backend.evaluation import hybrid_comparison as hc

    def cfg(*complete):
        return {"classes": {"complete": list(complete)}}

    configs = {
        "semantic-k5": cfg("a", "b"), "semantic-k10": cfg("a", "b", "c"),
        "lexical-k5": cfg(), "lexical-k10": cfg("d"),
        "hybrid-k5": cfg("a", "b", "d"), "hybrid-k10": cfg("a", "c"),
    }  # fmt: skip
    queries = [SimpleNamespace(query_id=q) for q in "abcde"]
    out = hc.compare(configs, SimpleNamespace(queries=queries))
    assert out["hybrid-k5-vs-semantic-k5"]["improved"] == ["d"]
    assert out["hybrid-k10-vs-semantic-k10"]["regressed"] == ["b"]
    assert out["lexical-k10-vs-semantic-k10"] == {
        "improved": ["d"], "regressed": ["a", "b", "c"],
        "both_complete": 0, "neither_complete": 1,
    }  # fmt: skip
    assert hc.ABBREVIATION.search("How does ATP 7-22.02 define a grip?")
    assert not hc.ABBREVIATION.search("How do I perform the Rower?")


def test_historical_check_reports_differing_rankings():
    from backend.evaluation import hybrid_comparison as hc

    def entry(retrieved, complete):
        return {
            "per_query": {"q": {"retrieved": retrieved}},
            "classes": {"complete": complete},
            "aggregate": {"hit": 1.0},
        }

    baseline = {
        "generated_at": "then",
        "configurations": {
            f"unfiltered-k{k}": entry(["a", "b"], ["q"]) for k in (5, 10, 20)
        },
    }
    configs = {f"semantic-k{k}": entry(["a", "b"], ["q"]) for k in (5, 10, 20)}
    configs["semantic-k10"] = entry(["b", "a"], [])
    out = hc.historical_check(configs, baseline)
    assert out["k5"]["rankings_identical"] and out["k20"]["aggregate_identical"]
    assert out["k10"]["differing_queries"] == ["q"]
    assert (out["k10"]["complete_then"], out["k10"]["complete_now"]) == (1, 0)


# --- comparison CLI safeguards (development only, sanitized errors) ----------------


@pytest.fixture
def cli(monkeypatch):
    """The comparison CLI with dataset loading recorded and the holdout
    loader booby-trapped; nothing reaches a real model or database."""
    from backend.evaluation import hybrid_comparison as hc
    from backend.evaluation import splits

    loaded: list[str] = []

    def development():
        loaded.append("development")
        return splits.load_development()

    def holdout(*args, **kwargs):
        raise AssertionError("the holdout split must never be loaded")

    real_load = splits.load_golden_dataset

    def guarded_load(path, *args, **kwargs):
        if "holdout" in str(path):
            raise AssertionError("the holdout file must never be opened")
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(splits, "load_holdout", holdout)
    monkeypatch.setattr(splits, "load_golden_dataset", guarded_load)
    monkeypatch.setattr(hc, "load_development", development)
    return hc, loaded


def test_cli_loads_only_development_and_sanitizes_database_errors(
    cli, monkeypatch, caplog
):
    hc, loaded = cli
    secret = f"password=hunter2 host=db.internal {SECRET}"

    class FakeService:
        fingerprint = FP

    monkeypatch.setattr(hc.EmbeddingService, "load", lambda *a, **k: FakeService())

    def failing_connect():
        raise psycopg.OperationalError(secret)

    monkeypatch.setattr(hc, "connect", failing_connect)
    caplog.set_level(logging.ERROR)
    assert hc.main(["--out", "/nonexistent-unused"]) == 1
    assert loaded == ["development"]
    assert "OperationalError" in caplog.text and "SQLSTATE" in caplog.text
    assert SECRET not in caplog.text and "hunter2" not in caplog.text


def test_cli_bad_baseline_fails_before_dataset_model_or_database(cli, tmp_path, caplog):
    hc, loaded = cli
    bad = tmp_path / "baseline.json"
    bad.write_text("{not json", encoding="utf-8")
    caplog.set_level(logging.ERROR)
    assert hc.main(["--baseline", str(bad)]) == 1
    assert hc.main(["--baseline", str(tmp_path / "missing.json")]) == 1
    assert loaded == []
    assert "JSONDecodeError" in caplog.text and "FileNotFoundError" in caplog.text


def test_cli_module_names_no_holdout_loader():
    from backend.evaluation import hybrid_comparison as hc

    source = Path(hc.__file__).read_text(encoding="utf-8")
    assert "load_development" in source
    assert "load_holdout" not in source and "load_split" not in source
