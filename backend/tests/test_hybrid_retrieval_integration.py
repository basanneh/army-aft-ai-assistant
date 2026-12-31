"""Lexical and hybrid retrieval against the real database (AFT-016).

Skipped unless ``AFT_DB_TESTS=1``. Each test ingests its own synthetic
editions (``atp-99-...``) with the fake embedding model through AFT-013's
ingestion; the ``Store`` teardown deletes exactly those rows.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import psycopg
import pytest
from psycopg.rows import dict_row
from test_vector_ingestion import CANARY, MARKDOWN
from test_vector_store_integration import Store, recording_service

from backend.database import connect
from backend.retrieval import (
    CollectionNotFoundError,
    HybridRequest,
    HybridRetriever,
    IncompatibleEmbeddingSpaceError,
    LexicalRequest,
    LexicalRetriever,
    RetrievalDatabaseError,
    RetrievalRequest,
    SemanticRetriever,
)
from backend.retrieval import lexical as lexical_module
from backend.retrieval.lexical import LEXICAL_SEARCH_SQL
from backend.retrieval.semantic import SEARCH_SQL
from backend.vector_store.migrations import migrate

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def database():
    if os.environ.get("AFT_DB_TESTS") != "1":
        pytest.skip("set AFT_DB_TESTS=1 (and the PG* variables) to run")
    with connect() as conn:
        migrate(conn)


@pytest.fixture
def store(database, tmp_path) -> Iterator[Store]:
    s = Store(tmp_path)
    yield s
    s.cleanup()


@pytest.fixture
def collection(store):
    cp = store.checkpoint(markdown=MARKDOWN + f"\n\n# 4. {CANARY}\n\nHold the plank.")
    svc, encoder = recording_service()
    report = store.ingest(cp, svc)
    return cp, report, svc, encoder


def lexical(set_id: int, query: str = "turn and lunge", conn=None, **kwargs):
    return LexicalRetriever().search(
        LexicalRequest(query=query, chunk_set_id=set_id, **kwargs), conn=conn
    )


def hybrid(svc, set_id: int, query: str = "turn and lunge", conn=None, **kwargs):
    retriever = HybridRetriever(SemanticRetriever(svc), LexicalRetriever())
    request = HybridRequest(
        query=query,
        chunk_set_id=set_id,
        space_fingerprint=kwargs.pop("fingerprint", svc.fingerprint),
        **kwargs,
    )
    return retriever.search(request, conn=conn)


def test_stored_search_vector_is_the_english_tsvector_of_the_original_text(
    collection, store
):
    _, report, _, _ = collection
    rows = store.query(
        "SELECT count(*) FILTER (WHERE search_vector IS DISTINCT FROM"
        " to_tsvector('english'::regconfig, text)), count(*)"
        " FROM aft.chunks WHERE chunk_set_id = %s",
        (report.chunk_set_id,),
    )
    assert rows == [(0, report.total_chunks)]


def test_lexical_results_preserve_text_metadata_and_ranks(collection):
    cp, report, _, _ = collection
    response = lexical(report.chunk_set_id)
    expected = {c.chunk_id: c for c in cp.document.chunks}
    assert response.results, "the turn and lunge chunk must match"
    top = response.results[0]
    chunk = expected[top.source.chunk_id]
    assert "turn and lunge" in top.source.text.lower()
    assert top.source.text == chunk.text != chunk.embedding_text
    assert (top.source.pages, top.source.page_labels, top.source.source_spans) == (
        chunk.pages, chunk.page_labels, chunk.source_spans,
    )  # fmt: skip
    assert (top.source.edition_id, top.source.chunk_set_id) == (
        chunk.edition_id,
        report.chunk_set_id,
    )
    assert top.lexical_score > 0 and top.rank == 1
    assert [r.rank for r in response.results] == list(
        range(1, len(response.results) + 1)
    )
    scores = [r.lexical_score for r in response.results]
    assert scores == sorted(scores, reverse=True)
    assert response.collection.eligible_chunks == report.total_chunks
    assert response.timings.encoding_ms == 0.0


def test_stemming_uses_the_english_configuration(collection):
    _, report, _, _ = collection
    # "starts" and "starting" share the English stem "start".
    assert lexical(report.chunk_set_id, "starting").results


@pytest.mark.parametrize("query", ["the and of", "zzqx unmatched", "a"])
def test_stop_words_and_unmatched_queries_return_empty(collection, query):
    _, report, _, _ = collection
    assert lexical(report.chunk_set_id, query).results == ()


def test_fewer_matches_than_top_k_are_returned_without_padding(collection):
    _, report, _, _ = collection
    response = lexical(report.chunk_set_id, "rower supine", top_k=50)
    assert 1 <= len(response.results) < 50


def test_filters_isolation_and_eligibility(collection, store):
    cp, report, svc, _ = collection
    set_id = report.chunk_set_id
    assert lexical(set_id, "starts", chapter=9999).results == ()
    by_class = lexical(set_id, "starts", top_k=100, content_class="exercise").results
    assert {r.source.content_class for r in by_class} == {"exercise"}

    other = store.checkpoint(markdown=MARKDOWN)
    other_set = store.ingest(other, svc).chunk_set_id
    mine = {c.chunk_id for c in cp.document.chunks}
    assert {
        r.source.chunk_id for r in lexical(set_id, "starts", top_k=100).results
    } <= mine
    assert all(r.source.chunk_set_id == other_set
               for r in lexical(other_set, "starts", top_k=100).results)  # fmt: skip

    # An ineligible chunk is never returned (its vector removed first, as AFT-013 requires).
    target = lexical(set_id, "turn and lunge").results[0].source.chunk_id
    store.query(
        "DELETE FROM aft.chunk_embeddings WHERE chunk_set_id = %s AND chunk_id = %s",
        (set_id, target),
    )
    store.query(
        "UPDATE aft.chunks SET eligible = false, exclusion_reason = 'test'"
        " WHERE chunk_set_id = %s AND chunk_id = %s",
        (set_id, target),
    )
    assert target not in {r.source.chunk_id for r in lexical(set_id, top_k=100).results}
    assert target not in {
        r.source.chunk_id for r in hybrid(svc, set_id, top_k=20).results
    }


def test_unknown_chunk_set_is_refused(database):
    with pytest.raises(CollectionNotFoundError):
        lexical(2**40)


def test_sql_and_tsquery_metacharacters_are_only_text(collection, store):
    _, report, svc, _ = collection
    before = store.query("SELECT count(*) FROM aft.chunks")
    # Punctuation and tsquery operators are not syntax for plainto_tsquery.
    operators = "rower'); -- \" & | ! :* <-> ( )"
    assert lexical(report.chunk_set_id, operators).results
    # Every word is ANDed: an injection attempt is a valid query with no match.
    hostile = "rower'); DROP TABLE aft.chunks; -- \" $1 %s %(top_k)s"
    assert lexical(report.chunk_set_id, hostile).results == ()
    assert hybrid(svc, report.chunk_set_id, hostile).results  # semantic candidates
    assert store.query("SELECT count(*) FROM aft.chunks") == before


def test_hybrid_fuses_both_methods_with_one_encoding_and_one_snapshot(
    collection, monkeypatch
):
    _, report, svc, encoder = collection
    statements: list[tuple[int, str, object]] = []
    original = psycopg.Cursor.execute

    def recording(self, query, params=None, **kwargs):
        statements.append((self.connection.info.backend_pid, query, params))
        return original(self, query, params, **kwargs)

    before = len(encoder.calls)
    monkeypatch.setattr(psycopg.Cursor, "execute", recording)
    with connect() as conn:
        conn.autocommit = True
        response = hybrid(svc, report.chunk_set_id, "rower supine", conn=conn,
                          top_k=3, candidate_k=5, chapter=1)  # fmt: skip
        assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
    assert len(encoder.calls) == before + 1
    begins = [s for s in statements if s[1].startswith("SET TRANSACTION")]
    assert len(begins) == 1  # one REPEATABLE READ, READ ONLY transaction
    (sem_params,) = [p for _, q, p in statements if q is SEARCH_SQL]
    (lex_params,) = [p for _, q, p in statements if q is LEXICAL_SEARCH_SQL]
    for key in ("chunk_set_id", "chapter", "content_class", "top_k"):
        assert sem_params[key] == lex_params[key]
    assert sem_params["top_k"] == 5
    assert len(response.results) <= 3
    top = response.results[0]
    assert "the rower" in top.source.text.lower()  # in both rankings
    assert top.semantic_rank is not None and top.lexical_rank is not None
    assert top.rrf_score == pytest.approx(
        1 / (60 + top.semantic_rank) + 1 / (60 + top.lexical_rank)
    )


def test_hybrid_with_no_lexical_match_returns_the_semantic_order(collection):
    _, report, svc, _ = collection
    response = hybrid(svc, report.chunk_set_id, "zzqx unmatched", top_k=3)
    semantic = SemanticRetriever(svc).search(
        RetrievalRequest(
            query="zzqx unmatched",
            chunk_set_id=report.chunk_set_id,
            space_fingerprint=svc.fingerprint,
            top_k=3,
        )  # fmt: skip
    )
    assert response.lexical_candidates == 0
    assert [r.source.chunk_id for r in response.results] == [
        r.chunk_id for r in semantic.results
    ]


def test_hybrid_verifies_the_embedding_space(collection):
    _, report, _, _ = collection
    other, _ = recording_service("minilm")
    with pytest.raises(IncompatibleEmbeddingSpaceError):
        hybrid(other, report.chunk_set_id)


def test_hybrid_lexical_failure_is_not_hidden(collection, monkeypatch):
    _, report, svc, _ = collection

    def failing(cur, request):
        cur.execute("SELECT 1/0", prepare=False)

    monkeypatch.setattr(lexical_module, "search_rows", failing)
    with pytest.raises(RetrievalDatabaseError) as raised:
        hybrid(svc, report.chunk_set_id)
    assert "DivisionByZero" in str(raised.value)


@pytest.mark.parametrize("autocommit", [True, False])
def test_a_caller_connection_is_left_unchanged(collection, autocommit):
    _, report, svc, _ = collection
    with connect() as conn:
        conn.autocommit = autocommit
        conn.row_factory = dict_row
        assert lexical(report.chunk_set_id, conn=conn).timings.connection_ms is None
        assert hybrid(svc, report.chunk_set_id, conn=conn).results
        assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
        assert conn.autocommit is autocommit and conn.row_factory is dict_row
        with conn.cursor() as cur:
            cur.execute("SHOW transaction_read_only")
            assert cur.fetchone()["transaction_read_only"] == "off"
