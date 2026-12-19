"""Semantic retrieval without a database (AFT-014): request validation, the
compatibility check before any work, query budget, connection preconditions,
error sanitization and CLI argument bounds.

The service is the real ``EmbeddingService`` over the fake encoder, as in the
AFT-011 and AFT-013 tests. Database behaviour is covered by
``test_semantic_retrieval_integration.py``.
"""

from __future__ import annotations

import contextlib
import types

import psycopg
import pytest
from embedding_fakes import FAKE_CONFIG, RecordingEncoder
from test_vector_ingestion import never_connect, service

from backend.embeddings import EmbeddingService, InputTooLongError
from backend.retrieval import (
    IncompatibleEmbeddingSpaceError,
    InvalidRetrievalRequestError,
    RetrievalDatabaseError,
    RetrievalError,
    RetrievalRequest,
    SemanticRetriever,
)
from backend.retrieval.__main__ import main

pytestmark = pytest.mark.unit

FP = "a" * 64
SECRET = "SECRET-ROW-CONTENT-4411"


def request(**changes) -> RetrievalRequest:
    fields = {"query": "How do I perform the rower?", "chunk_set_id": 1}
    fields["space_fingerprint"] = FP
    return RetrievalRequest(**{**fields, **changes})


def recording_retriever(connect=never_connect):
    encoder = RecordingEncoder(**FAKE_CONFIG["bge-small"])
    svc = service("bge-small", model=encoder, seq_len=512)
    return SemanticRetriever(svc, connect=connect), svc, encoder


@pytest.mark.parametrize(
    "changes",
    [
        {"query": ""},
        {"query": " \n\t "},
        {"query": b"rower"},
        {"query": None},
        {"top_k": 0},
        {"top_k": 101},
        {"top_k": True},
        {"top_k": 5.0},
        {"chunk_set_id": 0},
        {"chunk_set_id": True},
        {"chapter": 0},
        {"chapter": True},
        {"chapter": 2**31},
        {"content_class": "exercises"},
        {"space_fingerprint": FP[:12]},
        {"space_fingerprint": FP.upper()},
    ],
)
def test_invalid_requests_are_rejected_on_construction(changes):
    with pytest.raises(InvalidRetrievalRequestError):
        request(**changes)


def test_valid_request_defaults_and_bounds():
    r = request()
    assert (r.top_k, r.chapter, r.content_class) == (5, None, None)
    for value in (1, 100):
        assert request(top_k=value).top_k == value
    assert request(chapter=9999, content_class="exercise").chapter == 9999
    assert isinstance(InvalidRetrievalRequestError("x"), ValueError)


def test_incompatible_space_is_rejected_before_encoding_or_connecting():
    retriever, _, encoder = recording_retriever()
    with pytest.raises(IncompatibleEmbeddingSpaceError, match="equal dimensions"):
        retriever.search(request())  # FP is not the service's fingerprint
    assert encoder.calls == []


def test_query_over_the_token_budget_is_rejected_not_truncated():
    retriever, svc, encoder = recording_retriever()
    long_query = "word " * 600
    with pytest.raises(InputTooLongError):
        retriever.search(request(query=long_query, space_fingerprint=svc.fingerprint))
    assert encoder.calls == []  # never reached the encoder, never the database


def fake_connection(*, status=psycopg.pq.TransactionStatus.IDLE, error=None):
    """Enough of a psycopg connection for the code paths under test.

    ``error`` is raised when the transaction starts (as a failed BEGIN would),
    before any cursor is opened.
    """

    @contextlib.contextmanager
    def transaction():
        if error is not None:
            raise error
        yield

    return types.SimpleNamespace(
        closed=False,
        info=types.SimpleNamespace(transaction_status=status),
        transaction=transaction,
    )


def test_a_connection_in_a_transaction_is_refused_untouched():
    retriever, svc, encoder = recording_retriever()
    conn = fake_connection(status=psycopg.pq.TransactionStatus.INTRANS)
    with pytest.raises(RetrievalError, match="idle"):
        retriever.search(request(space_fingerprint=svc.fingerprint), conn=conn)
    assert encoder.calls == []


def test_database_errors_are_sanitized():
    error = psycopg.errors.UndefinedTable(f'relation "x" does not exist: {SECRET}')
    retriever, svc, _ = recording_retriever()
    with pytest.raises(RetrievalDatabaseError) as raised:
        retriever.search(
            request(space_fingerprint=svc.fingerprint),
            conn=fake_connection(error=error),
        )
    message = str(raised.value)
    assert SECRET not in message and "UndefinedTable" in message
    assert raised.value.__cause__ is None and raised.value.__suppress_context__


LEAK = f"{SECRET} password=hunter2 /home/someone/.cache/huggingface"


class FailingOwnedConnection:
    """An owned connection whose commit and close on exit fail."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        raise psycopg.OperationalError(f"server closed the connection: {LEAK}")


@pytest.mark.parametrize("stage", ["acquisition", "commit and close"])
def test_owned_connection_errors_are_sanitized(stage, monkeypatch):
    def failing_connect():
        if stage == "acquisition":
            raise psycopg.OperationalError(f"connection failed: {LEAK}")
        return FailingOwnedConnection()

    retriever, svc, _ = recording_retriever(connect=failing_connect)
    # The transaction itself succeeds; only the owned connection fails.
    monkeypatch.setattr(retriever, "_run", lambda *_: (None, [], 0.0))
    with pytest.raises(RetrievalDatabaseError) as raised:
        retriever.search(request(space_fingerprint=svc.fingerprint))
    assert "OperationalError" in str(raised.value)
    assert LEAK not in str(raised.value) and raised.value.__cause__ is None


def test_cli_reports_a_database_failure_without_its_message(
    monkeypatch, caplog, capsys
):
    _, svc, _ = recording_retriever()

    def failing_connect():
        raise psycopg.OperationalError(f"server said: {LEAK}")

    monkeypatch.setattr(
        "backend.retrieval.__main__.EmbeddingService.load", lambda *a, **k: svc
    )
    monkeypatch.setattr(
        "backend.retrieval.__main__.SemanticRetriever",
        lambda service: SemanticRetriever(service, connect=failing_connect),
    )
    argv = ["search", "q", "--chunk-set-id", "1", "--space", svc.fingerprint]
    assert main(argv) == 1
    out = capsys.readouterr()
    shown = caplog.text + out.out + out.err
    assert "RetrievalDatabaseError" in caplog.text
    assert SECRET not in shown and "hunter2" not in shown and "Traceback" not in shown


def test_cli_reports_a_model_cache_failure_without_paths(monkeypatch, caplog, capsys):
    called = []

    def missing_cache(*_args, **_kwargs):
        called.append(True)
        raise OSError(f"No such file: {LEAK}")

    real_load = EmbeddingService.load
    # Offline mode is process-wide; this test only needs the loader to fail.
    monkeypatch.setattr("backend.embeddings.service.apply_offline_mode", lambda: None)
    monkeypatch.setattr(
        "backend.retrieval.__main__.EmbeddingService.load",
        lambda *a, **k: real_load(*a, loader=missing_cache, **k),
    )
    assert main(["search", "q", "--chunk-set-id", "1", "--space", FP]) == 1
    out = capsys.readouterr()
    shown = caplog.text + out.out + out.err
    assert called and "ModelLoadError" in caplog.text
    assert "/home/someone" not in shown and SECRET not in shown
    assert "Traceback" not in shown


@pytest.mark.parametrize("repeat", ["0", "201", "x"])
def test_cli_bounds_repeat_and_requires_a_command(repeat, capsys):
    with pytest.raises(SystemExit) as raised:
        main(["search", "q", "--chunk-set-id", "1", "--space", FP, "--repeat", repeat])
    assert raised.value.code == 2
    assert main([]) == 2


def test_cli_rejects_an_invalid_request_before_loading_a_model(monkeypatch, caplog):
    def no_model(*_args, **_kwargs):
        raise AssertionError("model must not load")

    monkeypatch.setattr("backend.retrieval.__main__.EmbeddingService.load", no_model)
    assert main(["search", "q", "--chunk-set-id", "1", "--space", FP[:12]]) == 1
    assert "InvalidRetrievalRequestError" in caplog.text
