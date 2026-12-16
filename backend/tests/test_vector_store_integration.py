"""Vector storage against the real PostgreSQL + pgvector database (AFT-013).

Skipped unless ``AFT_DB_TESTS=1`` (see ``test_database_integration.py`` for
the setup). Runs as the runtime role ``aft_app``. Each test uses its own
synthetic edition (``atp-99-...``) with the fake embedding model, and its
teardown deletes exactly those editions' rows (and the fake embedding
spaces once unused); real data is never touched.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import threading
from collections.abc import Iterator

import numpy as np
import psycopg
import pytest
from embedding_fakes import FAKE_CONFIG, RecordingEncoder
from test_vector_ingestion import CANARY, MARKDOWN, make_checkpoint, service

from backend.database import connect
from backend.vector_store import ingest as ingest_module
from backend.vector_store.ingest import (
    CHUNKED_SOURCE,
    STANDALONE,
    IngestionConflictError,
    IngestionDatabaseError,
    IngestionError,
    ingest_checkpoint,
    ingest_prepared,
    load_checkpoint,
    prepare_checkpoint,
)
from backend.vector_store.migrations import migrate

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def database():
    if os.environ.get("AFT_DB_TESTS") != "1":
        pytest.skip("set AFT_DB_TESTS=1 (and the PG* variables) to run")
    with connect() as conn:
        migrate(conn)


class Store:
    """Runs ingestions and cleans up the editions it created."""

    def __init__(self, tmp_path) -> None:
        self.tmp_path = tmp_path
        self.editions: set[str] = set()
        self.spaces: set[str] = set()

    def checkpoint(self, **kwargs):
        cp = make_checkpoint(self.tmp_path, **kwargs)
        self.editions.add(cp.document.document.edition_id)
        return cp

    def ingest(self, cp, svc=None, *, verified: bool = True):
        svc = svc or service()
        self.spaces.add(svc.fingerprint)
        return ingest_checkpoint(
            cp.contextual,
            connect=connect,
            load_service=lambda: svc,
            chunked_source=cp.chunked if verified else None,
            allow_unverified=not verified,
        )

    def query(self, sql: str, params=()) -> list[tuple]:
        with connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall() if cur.description else []

    def snapshot(self, edition_id: str) -> dict[str, list]:
        """Every stored row of an edition (vectors as text), for comparisons."""
        where = (
            " WHERE chunk_set_id IN (SELECT chunk_set_id FROM aft.chunk_sets"
            " WHERE edition_id = %s)"
        )
        return {
            "edition": self.query(
                "SELECT * FROM aft.document_editions WHERE edition_id = %s",
                (edition_id,),
            ),
            "sets": self.query(
                "SELECT * FROM aft.chunk_sets WHERE edition_id = %s", (edition_id,)
            ),
            "chunks": self.query(
                "SELECT * FROM aft.chunks" + where + " ORDER BY ordinal", (edition_id,)
            ),
            "vectors": self.query(
                "SELECT chunk_id, space_fingerprint, embedding::text, inserted_at"
                " FROM aft.chunk_embeddings" + where + " ORDER BY 1, 2",
                (edition_id,),
            ),
        }

    def cleanup(self) -> None:
        editions = list(self.editions)
        sets = "SELECT chunk_set_id FROM aft.chunk_sets WHERE edition_id = ANY(%s)"
        with connect() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM aft.chunk_embeddings WHERE chunk_set_id IN ({sets})",
                (editions,),
            )
            cur.execute(
                f"DELETE FROM aft.chunks WHERE chunk_set_id IN ({sets})", (editions,)
            )
            cur.execute(
                "DELETE FROM aft.chunk_sets WHERE edition_id = ANY(%s)", (editions,)
            )
            cur.execute(
                "DELETE FROM aft.document_editions WHERE edition_id = ANY(%s)",
                (editions,),
            )
            cur.execute(
                "DELETE FROM aft.embedding_spaces s WHERE fingerprint = ANY(%s)"
                " AND NOT EXISTS (SELECT 1 FROM aft.chunk_embeddings e"
                " WHERE e.space_fingerprint = s.fingerprint)",
                (list(self.spaces),),
            )


@pytest.fixture
def store(database, tmp_path) -> Iterator[Store]:
    s = Store(tmp_path)
    yield s
    s.cleanup()


def recording_service(key: str = "bge-small", **kwargs):
    encoder = RecordingEncoder(**FAKE_CONFIG[key])
    return service(key, model=encoder, **kwargs), encoder


def encoded(encoder: RecordingEncoder) -> int:
    return sum(len(call[1]) for call in encoder.calls if call[0] == "document")


# --- 1, 11: first ingestion, metadata and citations --------------------------


def test_first_ingestion_stores_chunks_metadata_and_exact_vectors(store, caplog):
    cp = store.checkpoint(markdown=MARKDOWN + f"\n\n# 4. {CANARY}\n\nHold the plank.")
    svc, encoder = recording_service()
    caplog.set_level(logging.DEBUG)

    report = store.ingest(cp, svc)

    chunks = cp.document.chunks
    assert (report.total_chunks, report.eligible_chunks, report.excluded_chunks) == (
        len(chunks), len(chunks), {},
    )  # fmt: skip
    assert (report.existing_chunks, report.embedded_chunks) == (0, len(chunks))
    assert (report.inserted_chunks, report.inserted_vectors) == (
        len(chunks),
        len(chunks),
    )
    assert report.verification_stored == CHUNKED_SOURCE
    assert report.space_fingerprint == svc.fingerprint
    assert set(report.seconds) >= {
        "validation",
        "model_load",
        "inference",
        "database_write",
    }
    # No document text in logs or the report.
    assert CANARY not in caplog.text and CANARY not in json.dumps(report.to_dict())

    meta = cp.document.document
    edition = store.query(
        "SELECT source_pdf_sha256, pdf_fingerprint_verified, pdf_fingerprint_basis,"
        " document_id, total_pages FROM aft.document_editions WHERE edition_id = %s",
        (meta.edition_id,),
    )
    assert edition == [
        (meta.source_fingerprint.sha256, False, "supplied-pdf", meta.document_id,
         meta.total_pages)
    ]  # fmt: skip
    stored_set = store.query(
        "SELECT checkpoint_sha256, chunked_source_sha256, verification,"
        " verified_chunked_sha256, chunk_count FROM aft.chunk_sets WHERE edition_id = %s",
        (meta.edition_id,),
    )
    assert stored_set == [
        (report.checkpoint_sha256, cp.document.source.sha256, CHUNKED_SOURCE,
         cp.document.source.sha256, len(chunks))
    ]  # fmt: skip
    rows = store.query(
        "SELECT chunk_id, text, text_sha256, pages, page_labels, source_spans,"
        " chapter_number, chapter_title, heading_path, contextual_heading_path,"
        " content_class, embedding_text_sha256 FROM aft.chunks c JOIN aft.chunk_sets s"
        " USING (chunk_set_id) WHERE s.edition_id = %s ORDER BY ordinal",
        (meta.edition_id,),
    )
    for row, chunk in zip(rows, chunks, strict=True):
        assert row == (
            chunk.chunk_id, chunk.text, chunk.text_sha256, list(chunk.pages),
            [{"page_number": p.page_number, "label": p.label} for p in chunk.page_labels],
            [{"page_number": s.page_number, "start": s.start, "end": s.end}
             for s in chunk.source_spans],
            chunk.chapter.number, chunk.chapter.title, list(chunk.heading_path),
            list(chunk.contextual_heading_path), chunk.content_class,
            chunk.embedding_text_sha256,
        )  # fmt: skip

    stored = store.query(
        "SELECT e.embedding::text FROM aft.chunk_embeddings e JOIN aft.chunks c"
        " USING (chunk_set_id, chunk_id) JOIN aft.chunk_sets s USING (chunk_set_id)"
        " WHERE s.edition_id = %s ORDER BY c.ordinal",
        (meta.edition_id,),
    )
    vectors = np.array([json.loads(r[0]) for r in stored], dtype=np.float32)
    expected = service().embed_chunks(list(chunks))
    assert np.array_equal(vectors, expected)  # bit-exact float32 round trip


# --- 2: identical rerun ---------------------------------------------------------


def test_identical_rerun_performs_no_inference_and_no_inserts(store):
    cp = store.checkpoint()
    store.ingest(cp)
    before = store.snapshot(cp.document.document.edition_id)
    svc, encoder = recording_service()

    report = store.ingest(cp, svc)

    assert encoded(encoder) == 0
    assert (report.embedded_chunks, report.inserted_chunks, report.inserted_vectors) == (
        0, 0, 0,
    )  # fmt: skip
    assert report.existing_chunks == report.existing_vectors == len(cp.document.chunks)
    assert store.snapshot(cp.document.document.edition_id) == before


def test_trusted_verification_is_upgraded_but_never_downgraded(store):
    cp = store.checkpoint()
    first = store.ingest(cp, verified=False)
    assert first.verification_stored == STANDALONE

    upgraded = store.ingest(cp, verified=True)
    again = store.ingest(cp, verified=False)

    assert (upgraded.verification_upgraded, upgraded.verification_stored) == (
        True, CHUNKED_SOURCE,
    )  # fmt: skip
    assert (again.verification_applied, again.verification_stored) == (
        STANDALONE, CHUNKED_SOURCE,
    )  # fmt: skip
    assert again.inserted_chunks == again.embedded_chunks == 0


# --- 3: incremental completion ---------------------------------------------------


def test_only_missing_eligible_chunks_of_the_same_checkpoint_are_embedded(store):
    cp = store.checkpoint()
    store.ingest(cp)
    chunks = cp.document.chunks
    edition = cp.document.document.edition_id
    in_set = (
        "chunk_set_id = (SELECT chunk_set_id FROM aft.chunk_sets WHERE edition_id = %s)"
    )
    # A valid subset of the unchanged checkpoint: drop one chunk entirely and
    # one chunk's vector only.
    store.query(
        f"DELETE FROM aft.chunk_embeddings WHERE {in_set} AND chunk_id = ANY(%s)",
        (edition, [chunks[0].chunk_id, chunks[1].chunk_id]),
    )
    store.query(
        f"DELETE FROM aft.chunks WHERE {in_set} AND chunk_id = %s",
        (edition, chunks[0].chunk_id),
    )
    svc, encoder = recording_service()

    report = store.ingest(cp, svc)

    assert encoded(encoder) == 2
    assert (report.existing_chunks, report.existing_vectors) == (
        len(chunks) - 1, len(chunks) - 2,
    )  # fmt: skip
    assert (report.inserted_chunks, report.inserted_vectors) == (1, 2)


# --- 4, 5, C12: conflicts ---------------------------------------------------------


CONFLICTS = {
    "text-hash": "UPDATE aft.chunks SET text_sha256 = repeat('0', 64) WHERE {where}",
    "metadata": "UPDATE aft.chunks SET content_class = 'index' WHERE {where}",
    "page-labels": "UPDATE aft.chunks SET page_labels = '[]' WHERE {where}",
    "prepared-input": (
        "DELETE FROM aft.chunk_embeddings WHERE {where};"
        " UPDATE aft.chunks SET prepared_input_sha256 = repeat('0', 64) WHERE {where}"
    ),
    "extra-stored-chunk": (
        "INSERT INTO aft.chunks SELECT chunk_set_id, chunk_id || '-extra', ordinal + 1000,"
        " section_id, chunk_index, start_offset, end_offset, text, text_sha256,"
        " embedding_text_sha256, prepared_input_sha256, document_input,"
        " normalization_version, pages, page_labels, source_spans, chapter_number,"
        " chapter_title, heading_path, contextual_heading_path, parent_section_id,"
        " depth, kind, drill_group_id, region, region_kind, content_class,"
        " heading_only, whitespace_only, damaged, eligible, exclusion_reason"
        " FROM aft.chunks WHERE {where}"
    ),
}


@pytest.mark.parametrize("conflict", sorted(CONFLICTS))
def test_conflicting_stored_rows_stop_ingestion_without_changes(store, conflict):
    cp = store.checkpoint()
    store.ingest(cp)
    edition = cp.document.document.edition_id
    where = (
        "chunk_set_id = (SELECT chunk_set_id FROM aft.chunk_sets WHERE edition_id ="
        f" '{edition}') AND chunk_id = '{cp.document.chunks[0].chunk_id}'"
    )  # test-controlled values only
    store.query(CONFLICTS[conflict].format(where=where))
    before = store.snapshot(edition)
    svc, encoder = recording_service()

    with pytest.raises(IngestionConflictError) as info:
        store.ingest(cp, svc)

    assert cp.document.chunks[0].chunk_id in str(info.value)
    assert encoded(encoder) == 0
    assert store.snapshot(edition) == before


def test_changed_checkpoint_under_the_same_identity_is_rejected(store):
    number = 123_456_789 + os.getpid()
    first = store.checkpoint(number=number)
    store.ingest(first)
    changed = store.checkpoint(
        number=number, markdown=MARKDOWN.replace("Sit up", "Sit")
    )
    before = store.snapshot(first.document.document.edition_id)

    with pytest.raises(IngestionConflictError, match="different checkpoint"):
        store.ingest(changed)
    assert store.snapshot(first.document.document.edition_id) == before


# --- 6: embedding-space isolation ---------------------------------------------------


def test_a_second_embedding_space_never_mixes_with_the_first(store):
    cp = store.checkpoint()
    first = store.ingest(cp)
    edition = cp.document.document.edition_id
    before = store.snapshot(edition)["vectors"]
    svc, encoder = recording_service("minilm", seq_len=512)

    second = store.ingest(cp, svc)

    assert second.space_fingerprint != first.space_fingerprint
    assert (second.inserted_chunks, second.inserted_vectors) == (
        0,
        len(cp.document.chunks),
    )
    assert encoded(encoder) == len(cp.document.chunks)
    after = store.snapshot(edition)["vectors"]
    assert [v for v in after if v[1] == first.space_fingerprint] == before
    assert len(after) == 2 * len(cp.document.chunks)


# --- 9: rollback -------------------------------------------------------------------


def test_a_failure_while_writing_rolls_back_everything(store, monkeypatch):
    committed = store.checkpoint()
    store.ingest(committed)
    before = store.snapshot(committed.document.document.edition_id)
    cp = store.checkpoint()
    real = ingest_module._vector_literal
    calls = []

    def fail_on_second(vector):
        calls.append(1)
        return "[1,0,0]" if len(calls) == 2 else real(vector)  # wrong width

    monkeypatch.setattr(ingest_module, "_vector_literal", fail_on_second)

    with pytest.raises(IngestionDatabaseError) as info:
        store.ingest(cp)

    assert "SQLSTATE" in str(info.value) and "[1,0,0]" not in str(info.value)
    assert store.snapshot(cp.document.document.edition_id) == {
        "edition": [], "sets": [], "chunks": [], "vectors": [],
    }  # fmt: skip
    assert store.snapshot(committed.document.document.edition_id) == before


# --- 10: concurrency -------------------------------------------------------------


def _race(store, monkeypatch, checkpoints) -> list[object]:
    """Both runs read the (empty) database before either writes."""
    barrier = threading.Barrier(len(checkpoints), timeout=30)
    real_embed = ingest_module.embed_chunks

    def embed_after_both_read(*args, **kwargs):
        barrier.wait()
        return real_embed(*args, **kwargs)

    monkeypatch.setattr(ingest_module, "embed_chunks", embed_after_both_read)
    results: list[object] = [None] * len(checkpoints)

    def run(index, cp):
        document, digest, level = load_checkpoint(
            cp.contextual, chunked_source=cp.chunked
        )
        svc = service()
        store.spaces.add(svc.fingerprint)
        prepared = prepare_checkpoint(document, digest, level, svc)
        try:
            with connect() as conn:
                conn.autocommit = True  # the ingest_prepared contract
                results[index] = ingest_prepared(conn, svc, prepared)[0]
        except Exception as error:  # noqa: BLE001 - recorded for the assertions
            results[index] = error

    threads = [
        threading.Thread(target=run, args=(i, cp)) for i, cp in enumerate(checkpoints)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    return results


def test_concurrent_identical_ingestions_store_each_row_once(store, monkeypatch):
    cp = store.checkpoint()

    results = _race(store, monkeypatch, [cp, cp])

    assert all(not isinstance(r, Exception) for r in results), results
    n = len(cp.document.chunks)
    assert sum(r.inserted_chunks for r in results) == n
    assert sum(r.inserted_vectors for r in results) == n
    snapshot = store.snapshot(cp.document.document.edition_id)
    assert (
        len(snapshot["sets"]),
        len(snapshot["chunks"]),
        len(snapshot["vectors"]),
    ) == (1, n, n)


def test_concurrent_conflicting_ingestions_leave_only_the_winner(store, monkeypatch):
    number = 223_456_789 + os.getpid()
    a = store.checkpoint(number=number)
    b = store.checkpoint(number=number, markdown=MARKDOWN.replace("Sit up", "Sit"))

    results = _race(store, monkeypatch, [a, b])

    errors = [r for r in results if isinstance(r, Exception)]
    winners = [r for r in results if not isinstance(r, Exception)]
    assert len(winners) == 1 and len(errors) == 1, results
    assert isinstance(errors[0], IngestionConflictError | IngestionDatabaseError)
    stored = store.query(
        "SELECT checkpoint_sha256 FROM aft.chunk_sets WHERE edition_id = %s",
        (a.document.document.edition_id,),
    )
    assert stored == [(winners[0].checkpoint_sha256,)]


# --- 12: parameterized SQL and least privilege --------------------------------------


def test_hostile_text_is_stored_verbatim_as_the_runtime_role(store):
    hostile = "Quote ' and \"; DROP TABLE aft.chunks; -- $1 %s {x}"
    cp = store.checkpoint(markdown=MARKDOWN + f"\n\n# 4. PLANK\n\n{hostile}")

    store.ingest(cp)

    texts = store.query(
        "SELECT text FROM aft.chunks c JOIN aft.chunk_sets s USING (chunk_set_id)"
        " WHERE s.edition_id = %s",
        (cp.document.document.edition_id,),
    )
    assert any(hostile in t[0] for t in texts)
    assert store.query("SELECT to_regclass('aft.chunks') IS NOT NULL") == [(True,)]
    user, superuser = store.query(
        "SELECT current_user, rolsuper FROM pg_roles WHERE rolname = current_user"
    )[0]
    assert (user, superuser) == (os.environ["PGUSER"], False)
    with pytest.raises(psycopg.errors.InsufficientPrivilege), connect() as conn:
        conn.execute("CREATE TABLE public.aft013_not_allowed (id int)")


def test_an_excluded_chunk_can_never_receive_a_vector(store):
    cp = store.checkpoint()
    store.ingest(cp)
    edition = cp.document.document.edition_id
    in_set = (
        "chunk_set_id = (SELECT chunk_set_id FROM aft.chunk_sets WHERE edition_id = %s)"
    )
    chunk_id = cp.document.chunks[0].chunk_id
    store.query(
        f"DELETE FROM aft.chunk_embeddings WHERE {in_set} AND chunk_id = %s",
        (edition, chunk_id),
    )
    store.query(
        f"UPDATE aft.chunks SET eligible = false, exclusion_reason = 'test'"
        f" WHERE {in_set} AND chunk_id = %s",
        (edition, chunk_id),
    )
    vector = "[" + ",".join(["1"] + ["0"] * 383) + "]"
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        store.query(
            "INSERT INTO aft.chunk_embeddings (chunk_set_id, chunk_id, space_fingerprint,"
            " prepared_input_sha256, embedding) SELECT chunk_set_id, chunk_id, %s,"
            f" prepared_input_sha256, %s FROM aft.chunks WHERE {in_set} AND chunk_id = %s",
            (service().fingerprint, vector, edition, chunk_id),
        )


def test_float32_vectors_round_trip_exactly(store):
    """The vector literal reproduces float32 values bit for bit."""
    rng = np.random.default_rng(13)
    vector = rng.standard_normal(384).astype(np.float32)
    vector /= np.linalg.norm(vector)
    text = store.query(
        "SELECT %s::extensions.vector::text", (ingest_module._vector_literal(vector),)
    )
    assert np.array_equal(np.array(json.loads(text[0][0]), dtype=np.float32), vector)


def test_report_dataclass_has_no_text_fields():
    fields = {f.name for f in dataclasses.fields(ingest_module.IngestionReport)}
    assert not fields & {"text", "embedding_text", "content"}


# --- C7: command line --------------------------------------------------------------


def test_cli_migrates_ingests_and_reports_without_document_text(
    store, monkeypatch, capsys, caplog
):
    from backend.vector_store import __main__ as cli

    cp = store.checkpoint(markdown=MARKDOWN + f"\n\n# 4. {CANARY}\n\nHold the plank.")
    svc = service()
    store.spaces.add(svc.fingerprint)
    monkeypatch.setattr(cli.EmbeddingService, "load", lambda *a, **k: svc)
    caplog.set_level(logging.INFO)

    assert cli.main(["migrate"]) == 0
    args = ["ingest", str(cp.contextual), "--chunked", str(cp.chunked), "--json"]
    assert cli.main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert cli.main(args[:-1]) == 0  # text report
    text_report = capsys.readouterr().out

    assert first["inserted_chunks"] == len(cp.document.chunks)
    assert "inserted_chunks          0" in text_report
    assert "embedded_chunks          0" in text_report
    for output in (json.dumps(first), text_report, caplog.text):
        assert CANARY not in output
        assert os.environ["PGPASSWORD"] not in output
    with pytest.raises(SystemExit) as info:  # --chunked or --unverified required
        cli.main(["ingest", str(cp.contextual)])
    assert info.value.code == 2


# --- C19: one edition per PDF fingerprint -------------------------------------------


def test_a_pdf_stored_under_another_edition_is_a_conflict_before_inference(store):
    pdf = "c" * 63 + str(os.getpid() % 10)
    first = store.checkpoint(pdf_sha256=pdf)
    store.ingest(first)
    other = store.checkpoint(pdf_sha256=pdf)  # another edition, same PDF bytes
    before = store.snapshot(first.document.document.edition_id)
    svc, encoder = recording_service()

    with pytest.raises(IngestionConflictError, match="already stored as edition"):
        store.ingest(other, svc)

    assert encoded(encoder) == 0
    assert store.snapshot(first.document.document.edition_id) == before
    assert store.snapshot(other.document.document.edition_id)["edition"] == []


def test_concurrent_editions_of_one_pdf_fail_as_a_conflict_not_a_foreign_key(
    store, monkeypatch
):
    pdf = "d" * 63 + str(os.getpid() % 10)
    a = store.checkpoint(pdf_sha256=pdf)
    b = store.checkpoint(pdf_sha256=pdf)

    results = _race(store, monkeypatch, [a, b])

    errors = [r for r in results if isinstance(r, Exception)]
    assert len(errors) == 1, results
    assert isinstance(errors[0], IngestionConflictError), errors[0]
    assert "already stored as edition" in str(errors[0])


# --- C20: one chunk-set identity per checkpoint ---------------------------------------


def _rebind_checkpoint(store, cp) -> None:
    """Simulate a changed rules version: same checkpoint bytes, other identity."""
    store.query(
        "UPDATE aft.chunk_sets SET contextual_rules_version = 'old' WHERE edition_id = %s",
        (cp.document.document.edition_id,),
    )


def test_a_checkpoint_bound_to_another_identity_is_a_conflict_before_inference(store):
    cp = store.checkpoint()
    store.ingest(cp)
    _rebind_checkpoint(store, cp)
    before = store.snapshot(cp.document.document.edition_id)
    svc, encoder = recording_service()

    with pytest.raises(IngestionConflictError, match="already bound to chunk set"):
        store.ingest(cp, svc)

    assert encoded(encoder) == 0
    assert store.snapshot(cp.document.document.edition_id) == before


def test_a_skipped_chunk_set_insert_is_a_conflict_not_a_crash(store, monkeypatch):
    """If the preflight misses it (a concurrent run), the write path catches it."""
    cp = store.checkpoint()
    store.ingest(cp)
    _rebind_checkpoint(store, cp)
    before = store.snapshot(cp.document.document.edition_id)
    real = ingest_module._conflicts
    monkeypatch.setattr(
        ingest_module,
        "_conflicts",
        lambda state, p, complete: [
            c for c in real(state, p, complete=complete) if "already bound" not in c
        ],
    )

    with pytest.raises(IngestionConflictError, match="different identity"):
        store.ingest(cp)
    assert store.snapshot(cp.document.document.edition_id) == before


# --- C22: connection contract ---------------------------------------------------------


@pytest.mark.parametrize("state", ["not-autocommit", "in-transaction"])
def test_ingest_prepared_requires_an_idle_autocommit_connection(store, state):
    cp = store.checkpoint()
    document, digest, level = load_checkpoint(cp.contextual, chunked_source=cp.chunked)
    svc = service()
    prepared = prepare_checkpoint(document, digest, level, svc)

    with connect() as conn:
        if state == "not-autocommit":
            with pytest.raises(IngestionError, match="idle connection in autocommit"):
                ingest_prepared(conn, svc, prepared)
            assert conn.autocommit is False  # the caller's setting is unchanged
        else:
            conn.autocommit = True
            with conn.transaction():
                conn.execute("CREATE TEMP TABLE caller_owned (id int)")
                with pytest.raises(IngestionError, match="idle connection"):
                    ingest_prepared(conn, svc, prepared)
                # The caller's transaction is untouched and still usable.
                conn.execute("INSERT INTO caller_owned VALUES (1)")
                assert conn.execute("SELECT count(*) FROM caller_owned").fetchone() == (
                    1,
                )
    assert store.snapshot(cp.document.document.edition_id)["edition"] == []
