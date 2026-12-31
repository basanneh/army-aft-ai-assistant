"""BM25 retrieval against the real database (AFT-016 follow-up).

Skipped unless ``AFT_DB_TESTS=1``. Uses the synthetic editions and the fake
embedding model of ``test_hybrid_retrieval_integration``, whose fixture deletes
exactly its own rows.
"""

from __future__ import annotations

import psycopg
import pytest
from test_hybrid_retrieval_integration import (  # noqa: F401  (fixtures)
    collection,
    database,
    store,
)

from backend.database import connect
from backend.retrieval import (
    Bm25Retriever,
    CollectionNotFoundError,
    HybridRequest,
    HybridRetriever,
    LexicalIndexError,
    LexicalRequest,
    LexicalRetriever,
    RetrievalDatabaseError,
    SemanticRetriever,
)

pytestmark = pytest.mark.integration

# ruff: noqa: F811


def search(retriever, set_id, query="turn and lunge", conn=None, **kwargs):
    request = LexicalRequest(query=query, chunk_set_id=set_id, **kwargs)
    return retriever.search(request, conn=conn)


def test_stored_positions_count_every_token_the_parser_emits(collection, store):
    _, report, _, _ = collection
    rows = store.query(
        """
        WITH stored AS (
            SELECT c.chunk_id, u.lexeme, cardinality(u.positions) AS n
            FROM aft.chunks c, unnest(c.search_vector) u
            WHERE c.chunk_set_id = %(id)s
        ), parsed AS (
            SELECT c.chunk_id, l AS lexeme, count(*) AS n
            FROM aft.chunks c, ts_debug('english', c.text) t, unnest(t.lexemes) l
            WHERE c.chunk_set_id = %(id)s GROUP BY 1, 2
        )
        SELECT count(*) FILTER (WHERE stored.n IS DISTINCT FROM parsed.n), count(*)
        FROM stored FULL JOIN parsed USING (chunk_id, lexeme)
        """,
        {"id": report.chunk_set_id},
    )
    ((different, total),) = rows
    assert different == 0 and total > 0


def test_results_carry_the_same_source_as_postgresql_search(collection):
    _, report, _, _ = collection
    set_id = report.chunk_set_id
    bm25 = search(Bm25Retriever.build(set_id), set_id, top_k=50)
    full_text = search(LexicalRetriever(), set_id, top_k=50)
    assert (bm25.method, full_text.method) == ("bm25", "ts_rank_cd")
    assert bm25.collection == full_text.collection
    assert "turn and lunge" in bm25.results[0].source.text.lower()
    # Every full-text match has all words, so BM25 finds it too, identically.
    by_id = {r.source.chunk_id: r.source for r in bm25.results}
    assert full_text.results
    for result in full_text.results:
        assert by_id[result.source.chunk_id] == result.source
    scores = [r.lexical_score for r in bm25.results]
    assert scores == sorted(scores, reverse=True) and scores[-1] > 0


def test_a_question_matches_without_containing_every_word(collection):
    _, report, _, _ = collection
    set_id = report.chunk_set_id
    query = "How many zzqx does the turn and lunge have?"
    assert search(LexicalRetriever(), set_id, query).results == ()
    assert search(Bm25Retriever.build(set_id), set_id, query).results


@pytest.mark.parametrize("query", ["the and of", "zzqx", "'); DROP TABLE x; -- zzqx"])
def test_no_match_is_valid_and_leaves_the_semantic_order(collection, query):
    _, report, svc, _ = collection
    set_id = report.chunk_set_id
    bm25 = Bm25Retriever.build(set_id)
    assert search(bm25, set_id, query).results == ()
    response = HybridRetriever(SemanticRetriever(svc), bm25).search(
        HybridRequest(query, set_id, svc.fingerprint, top_k=3)
    )
    assert (response.lexical_candidates, response.lexical_method) == (0, "bm25")
    assert [r.semantic_rank for r in response.results] == [1, 2, 3]


def test_filters_and_hybrid_fusion(collection):
    _, report, svc, _ = collection
    set_id = report.chunk_set_id
    bm25 = Bm25Retriever.build(set_id)
    everything = {
        r.source.chunk_id: r for r in search(bm25, set_id, "starts", top_k=100).results
    }
    filtered = search(bm25, set_id, "starts", top_k=100, content_class="exercise")
    assert filtered.results
    for r in filtered.results:
        assert r.source.content_class == "exercise"
        assert r.lexical_score == everything[r.source.chunk_id].lexical_score
    assert search(bm25, set_id, "starts", chapter=9999).results == ()

    response = HybridRetriever(SemanticRetriever(svc), bm25).search(
        HybridRequest("rower supine", set_id, svc.fingerprint, top_k=5, chapter=1)
    )
    keys = [r.source.chunk_id for r in response.results]
    assert len(keys) == len(set(keys))
    assert all(r.source.chapter.number == 1 for r in response.results)
    assert response.lexical_candidates > 0


CHANGES = {
    "text": "UPDATE aft.chunks SET text = text || ' zebra' WHERE {one}",
    "chapter": "UPDATE aft.chunks SET chapter_number = 77 WHERE {one}",
    "content class": "UPDATE aft.chunks SET content_class = 'front-matter' WHERE {one}",
    "checkpoint": "UPDATE aft.chunk_sets SET checkpoint_sha256 = repeat('0', 64)"
    " WHERE chunk_set_id = %(id)s",
}
ONE = "chunk_set_id = %(id)s AND ordinal = 0"


@pytest.mark.parametrize("change", CHANGES)
def test_a_changed_collection_is_refused_until_the_index_is_rebuilt(collection, change):
    """Each change keeps the number of chunks. Rolled back afterwards."""
    _, report, svc, _ = collection
    set_id = report.chunk_set_id
    bm25 = Bm25Retriever.build(set_id)
    with connect() as conn, conn.transaction(force_rollback=True):
        changed = conn.execute(CHANGES[change].format(one=ONE), {"id": set_id})
        assert changed.rowcount == 1
        with (
            conn.cursor(row_factory=psycopg.rows.dict_row) as cur,
            pytest.raises(LexicalIndexError, match="changed after its BM25 index"),
        ):
            bm25.rows(cur, LexicalRequest(query="lunge", chunk_set_id=set_id))
    assert search(bm25, set_id).results  # unchanged again


def test_a_newly_ineligible_chunk_makes_the_index_stale(collection, store):
    _, report, svc, _ = collection
    set_id = report.chunk_set_id
    bm25 = Bm25Retriever.build(set_id)
    hybrid = HybridRetriever(SemanticRetriever(svc), bm25)
    request = HybridRequest("turn and lunge", set_id, svc.fingerprint)
    target = search(bm25, set_id).results[0].source.chunk_id
    where = " WHERE chunk_set_id = %s AND chunk_id = %s"
    store.query("DELETE FROM aft.chunk_embeddings" + where, (set_id, target))
    store.query(
        "UPDATE aft.chunks SET eligible = false, exclusion_reason = 'test'" + where,
        (set_id, target),
    )
    with pytest.raises(LexicalIndexError):
        hybrid.search(request)  # no semantic fallback
    rebuilt = Bm25Retriever.build(set_id)
    found = search(rebuilt, set_id, top_k=100).results
    assert target not in {r.source.chunk_id for r in found}


def test_build_failures_are_typed_and_sanitized(database):
    with pytest.raises(CollectionNotFoundError):
        Bm25Retriever.build(2**40)

    def down():
        raise psycopg.OperationalError("password=hunter2")

    with pytest.raises(RetrievalDatabaseError) as raised:
        Bm25Retriever.build(1, connect=down)
    assert "hunter2" not in str(raised.value)
