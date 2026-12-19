"""Semantic retrieval against the real PostgreSQL + pgvector database (AFT-014).

Skipped unless ``AFT_DB_TESTS=1``. Each test ingests its own synthetic
editions (``atp-99-...``) with the fake embedding model through AFT-013's
ingestion, and the ``Store`` teardown deletes exactly those rows; the real
corpus is never touched.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator

import numpy as np
import psycopg
import pytest
from psycopg.rows import dict_row
from test_vector_ingestion import CANARY, MARKDOWN
from test_vector_store_integration import Store, encoded, recording_service

from backend.database import connect
from backend.retrieval import (
    CollectionNotFoundError,
    IncompatibleEmbeddingSpaceError,
    IncompleteCollectionError,
    RetrievalRequest,
    SemanticRetriever,
)
from backend.retrieval.semantic import (
    COLLECTION_SQL,
    SEARCH_SQL,
    read_only_transaction,
    space_sha256,
)
from backend.vector_store.migrations import migrate

pytestmark = pytest.mark.integration

QUERY = "How do I perform the turn and lunge?"
QUERY_CANARY = "QUERY-CANARY-5520"
TWIN = "\n\n# 3. ROWER\n\nThe rower starts in the supine position with arms overhead. Sit up."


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
    """One ingested synthetic edition: checkpoint, report, service, encoder."""
    cp = store.checkpoint(markdown=MARKDOWN + f"\n\n# 4. {CANARY}\n\nHold the plank.")
    svc, encoder = recording_service()
    report = store.ingest(cp, svc)
    return cp, report, svc, encoder


def search(svc, set_id: int, conn=None, **kwargs):
    request = RetrievalRequest(
        query=kwargs.pop("query", QUERY),
        chunk_set_id=set_id,
        space_fingerprint=kwargs.pop("fingerprint", svc.fingerprint),
        **kwargs,
    )
    return SemanticRetriever(svc).search(request, conn=conn)


def stored_vectors(set_id: int, fingerprint: str) -> tuple[list[str], np.ndarray]:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT c.chunk_id, e.embedding::text FROM aft.chunk_embeddings e"
            " JOIN aft.chunks c USING (chunk_set_id, chunk_id)"
            " WHERE e.chunk_set_id = %s AND e.space_fingerprint = %s ORDER BY c.ordinal",
            (set_id, fingerprint),
        )
        rows = cur.fetchall()
    return [r[0] for r in rows], np.array([json.loads(r[1]) for r in rows], np.float32)


# --- results, ordering and metadata -------------------------------------------


def test_results_preserve_original_text_and_citation_metadata(collection):
    cp, report, svc, _ = collection
    response = search(svc, report.chunk_set_id, top_k=100)

    meta = cp.document.document
    c = response.collection
    assert (c.chunk_set_id, c.edition_id, c.document_id, c.publication_number) == (
        report.chunk_set_id, meta.edition_id, meta.document_id, meta.publication_number,
    )  # fmt: skip
    assert (c.verification, c.pdf_fingerprint_verified) == ("chunked-source", False)
    assert (c.space_fingerprint, c.eligible_chunks) == (
        svc.fingerprint,
        report.total_chunks,
    )

    expected = {chunk.chunk_id: chunk for chunk in cp.document.chunks}
    assert sorted(r.chunk_id for r in response.results) == sorted(expected)
    for r in response.results:
        chunk = expected[r.chunk_id]
        assert r.text == chunk.text != chunk.embedding_text  # original, not prepared
        assert (r.text_sha256, r.ordinal, r.section_id) == (
            chunk.text_sha256, chunk.ordinal, chunk.section_id,
        )  # fmt: skip
        assert (r.document_id, r.edition_id) == (chunk.document_id, chunk.edition_id)
        assert (r.pages, r.page_labels, r.source_spans) == (
            chunk.pages, chunk.page_labels, chunk.source_spans,
        )  # fmt: skip
        assert (r.chapter, r.heading_path, r.contextual_heading_path) == (
            chunk.chapter, chunk.heading_path, chunk.contextual_heading_path,
        )  # fmt: skip
        assert (r.content_class, r.region, r.drill_group_id) == (
            chunk.content_class, chunk.region, chunk.drill_group_id,
        )  # fmt: skip
        assert (r.heading_only, r.damaged) == (chunk.heading_only, chunk.damaged)
        assert (r.chunk_set_id, r.space_fingerprint) == (
            report.chunk_set_id,
            svc.fingerprint,
        )
    assert [r.rank for r in response.results] == list(range(1, len(expected) + 1))


def test_ranking_matches_exact_numpy_cosine_and_similarity_is_one_minus_distance(
    collection,
):
    _, report, svc, _ = collection
    ids, vectors = stored_vectors(report.chunk_set_id, svc.fingerprint)
    query = svc.embed_query(QUERY)
    distances = 1.0 - vectors.astype(np.float64) @ query.astype(np.float64)
    order = np.argsort(distances, kind="stable")  # ties keep ordinal order

    response = search(svc, report.chunk_set_id, top_k=3)

    assert [r.chunk_id for r in response.results] == [ids[i] for i in order[:3]]
    for r, i in zip(response.results, order, strict=False):
        assert abs(r.distance - distances[i]) <= 1e-6
        assert r.similarity == 1.0 - r.distance
    assert [r.distance for r in response.results] == sorted(
        r.distance for r in response.results
    )
    t = response.timings
    assert min(t.encoding_ms, t.connection_ms, t.database_ms, t.total_ms) >= 0


def test_equal_distances_are_ordered_by_document_order(store):
    """Identical sections give identical prepared inputs, hence equal vectors."""
    cp = store.checkpoint(markdown=MARKDOWN + TWIN)
    svc, _ = recording_service()
    report = store.ingest(cp, svc)
    twins = [c for c in cp.document.chunks if c.section_id.endswith("3-rower~2")]
    assert twins, [c.section_id for c in cp.document.chunks]

    results = search(svc, report.chunk_set_id, query="rower supine", top_k=100).results
    first, second = results[0], results[1]
    assert first.distance == second.distance
    assert first.text.split() == second.text.split()
    assert first.ordinal < second.ordinal


# --- collection and embedding-space isolation ---------------------------------


def test_collections_and_spaces_are_isolated(store):
    cp_a = store.checkpoint()
    cp_b = store.checkpoint()  # same text, another edition: same chunk ids
    bge, _ = recording_service("bge-small")
    minilm, _ = recording_service("minilm")
    set_a = store.ingest(cp_a, bge).chunk_set_id
    store.ingest(cp_a, minilm)  # a second space for the same chunk set
    set_b = store.ingest(cp_b, bge).chunk_set_id

    a = search(bge, set_a, top_k=100)
    assert a.collection.edition_id == cp_a.document.document.edition_id
    assert {r.chunk_set_id for r in a.results} == {set_a}
    assert len(a.results) == len(cp_a.document.chunks)  # no rows of set B
    assert search(minilm, set_a, top_k=100).collection.model_id.endswith("MiniLM-L6-v2")

    # Same 384 dimensions, different spaces: never mixed.
    with pytest.raises(IncompatibleEmbeddingSpaceError):
        search(minilm, set_a, fingerprint=bge.fingerprint)
    # A space that was never stored (another sequence limit).
    unstored = recording_service("bge-small", seq_len=256)[0]
    with pytest.raises(IncompatibleEmbeddingSpaceError, match="not stored"):
        search(unstored, set_a)
    # A stored space without vectors for this chunk set.
    with pytest.raises(CollectionNotFoundError, match="no vectors"):
        search(minilm, set_b)
    with pytest.raises(CollectionNotFoundError, match="does not exist"):
        search(bge, set_b + 10**9)


def test_stored_space_hashes_to_its_fingerprint(collection):
    _, _, svc, _ = collection
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT space FROM aft.embedding_spaces WHERE fingerprint = %s",
            (svc.fingerprint,),
        )
        (space,) = cur.fetchone()
    assert space_sha256(space) == svc.fingerprint == svc.space.fingerprint


def test_partially_embedded_collection_is_refused(collection, store):
    _, report, svc, _ = collection
    store.query(
        "DELETE FROM aft.chunk_embeddings WHERE chunk_set_id = %s AND chunk_id ="
        " (SELECT min(chunk_id) FROM aft.chunk_embeddings WHERE chunk_set_id = %s)",
        (report.chunk_set_id, report.chunk_set_id),
    )
    with pytest.raises(IncompleteCollectionError):
        search(svc, report.chunk_set_id)


# --- filters -------------------------------------------------------------------


def test_chapter_content_class_and_combined_filters(collection):
    cp, report, svc, _ = collection
    set_id = report.chunk_set_id
    exercises = {
        c.chunk_id for c in cp.document.chunks if c.content_class == "exercise"
    }
    others = {c.chunk_id for c in cp.document.chunks} - exercises
    assert exercises and others

    unfiltered = search(svc, set_id, top_k=100).results
    chapter = search(svc, set_id, top_k=100, chapter=1).results
    by_class = search(svc, set_id, top_k=100, content_class="exercise").results
    combined = search(svc, set_id, top_k=100, chapter=1, content_class="exercise")

    assert [r.chunk_id for r in chapter] == [r.chunk_id for r in unfiltered]
    assert {r.chunk_id for r in by_class} == exercises
    assert [r.chunk_id for r in combined.results] == [r.chunk_id for r in by_class]
    # Filtering never changes the query vector, so distances are identical.
    full = {r.chunk_id: r.distance for r in unfiltered}
    assert all(full[r.chunk_id] == r.distance for r in by_class)
    # Valid searches without matches return an empty result.
    assert search(svc, set_id, chapter=9999).results == ()
    assert search(svc, set_id, chapter=1, content_class="glossary").results == ()


# --- SQL parameters, read-only transactions and connections -------------------


@pytest.mark.parametrize("cursor_factory", [psycopg.Cursor, psycopg.ClientCursor])
def test_every_value_is_bound_as_a_parameter_never_in_the_sql_text(
    collection, monkeypatch, cursor_factory
):
    """Independent of query content: the executed text is the module constant,
    run by a server-binding cursor even on a caller's ``ClientCursor``
    connection."""
    _, report, svc, _ = collection
    executed: list[tuple[str, object]] = []
    cursor_types: set[type] = set()
    original = psycopg.Cursor.execute

    def recording_execute(self, query, params=None, **kwargs):
        executed.append((query, params))
        cursor_types.add(type(self))
        return original(self, query, params, **kwargs)

    monkeypatch.setattr(psycopg.Cursor, "execute", recording_execute)
    with connect() as conn:
        conn.cursor_factory = cursor_factory  # a caller's choice
        conn.autocommit = True
        search(svc, report.chunk_set_id, conn=conn, top_k=3)
        search(svc, report.chunk_set_id, conn=conn, top_k=7, chapter=1,
               content_class="exercise", query="high jumper")  # fmt: skip
        assert conn.cursor_factory is cursor_factory
    # ClientCursor subclasses Cursor, so it would be recorded too.
    assert cursor_types == {psycopg.Cursor}
    searches = [(q, p) for q, p in executed if q is SEARCH_SQL]
    collections = [(q, p) for q, p in executed if q is COLLECTION_SQL]
    assert len(searches) == 2 and len(collections) == 2
    (_, first), (_, second) = searches
    assert first["top_k"] == 3 and second["top_k"] == 7
    assert first["query_vector"] != second["query_vector"]
    for _, params in searches + collections:
        for value in params.values():
            if value is not None:
                assert str(value) not in SEARCH_SQL and str(value) not in COLLECTION_SQL
    # No other statement carries a request value either.
    for query, params in executed:
        assert params is None or query in (SEARCH_SQL, COLLECTION_SQL)


def test_sql_metacharacters_in_the_query_are_only_text(collection, store):
    _, report, svc, _ = collection
    before = store.query("SELECT count(*) FROM aft.chunks")
    hostile = "rower'); DROP TABLE aft.chunks; -- \" $1 %s %(top_k)s"
    assert search(svc, report.chunk_set_id, query=hostile).results
    assert store.query("SELECT count(*) FROM aft.chunks") == before


def test_retrieval_transaction_is_read_only_repeatable_read(database):
    with connect() as conn:
        conn.autocommit = True
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):  # noqa: SIM117
            with read_only_transaction(conn) as cur:
                cur.execute("SHOW transaction_isolation")
                assert cur.fetchone()["transaction_isolation"] == "repeatable read"
                cur.execute("CREATE TEMP TABLE should_fail (x int)")


@pytest.mark.parametrize("autocommit", [True, False])
def test_a_caller_connection_is_left_unchanged(collection, autocommit):
    _, report, svc, _ = collection
    with connect() as conn:
        conn.autocommit = autocommit
        conn.row_factory = dict_row  # a caller's choice (as in notebook 11)
        response = search(svc, report.chunk_set_id, conn=conn)
        assert response.results and response.timings.connection_ms is None
        assert not conn.closed and conn.autocommit is autocommit
        assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
        assert conn.row_factory is dict_row
        with conn.cursor() as cur:
            cur.execute("SHOW transaction_read_only")
            assert cur.fetchone()["transaction_read_only"] == "off"
            cur.execute("SHOW statement_timeout")
            assert cur.fetchone()["statement_timeout"] != "10s"


def test_repeated_searches_leave_no_prepared_statements(collection):
    """Past psycopg's auto-prepare threshold, the caller's session gains no
    prepared statements and keeps its own."""
    _, report, svc, _ = collection

    def prepared(conn) -> set[str]:
        with psycopg.Cursor(conn) as cur:
            cur.execute("SELECT name FROM pg_prepared_statements", prepare=False)
            return {name for (name,) in cur.fetchall()}

    with connect() as conn:
        conn.autocommit = True
        threshold = conn.prepare_threshold
        with conn.cursor() as cur:
            cur.execute("SELECT 1", prepare=True)  # the caller's own statement
        before = prepared(conn)
        assert before and threshold is not None
        for _ in range(threshold + 3):
            search(svc, report.chunk_set_id, conn=conn)
        assert prepared(conn) == before
        assert conn.prepare_threshold == threshold


def test_a_custom_jsonb_loader_on_a_caller_connection_changes_nothing(collection):
    _, report, svc, _ = collection
    expected = search(svc, report.chunk_set_id, chapter=1)
    with connect() as conn:
        conn.adapters.register_loader("jsonb", psycopg.types.string.TextLoader)
        got = search(svc, report.chunk_set_id, conn=conn, chapter=1)
        with conn.cursor() as cur:  # the caller's loader is still in place
            cur.execute("""SELECT '{"a": 1}'::jsonb""")
            assert cur.fetchone()[0] == '{"a": 1}'
    assert got.results and got.results == expected.results
    assert got.collection == expected.collection
    assert all(r.page_labels and r.source_spans for r in got.results)


# --- model reuse and log safety ------------------------------------------------


def test_one_service_is_reused_and_documents_are_never_re_embedded(collection, caplog):
    _, report, svc, encoder = collection
    after_ingest = encoded(encoder)
    encoder.calls.clear()
    caplog.set_level(logging.DEBUG)
    retriever = SemanticRetriever(svc)
    for query in (QUERY, f"rower {QUERY_CANARY}", "plank"):
        retriever.search(
            RetrievalRequest(query, report.chunk_set_id, svc.fingerprint, top_k=100)
        )

    assert after_ingest > 0
    assert [call[0] for call in encoder.calls] == ["query"] * 3
    assert CANARY not in caplog.text and QUERY_CANARY not in caplog.text
    assert "Retrieved" in caplog.text
