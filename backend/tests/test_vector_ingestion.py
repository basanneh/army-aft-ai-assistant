"""Vector ingestion before the database (AFT-013): validation, verification,
eligibility, token budget and vector checks, with a fake embedding model.

The service is the real ``EmbeddingService`` over the fake encoder from
``embedding_fakes`` (as in the AFT-011 tests), so its own validation runs.
Database behaviour is covered by ``test_vector_store_integration.py``.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import uuid
from pathlib import Path

import numpy as np
import pytest
from embedding_fakes import FAKE_CONFIG, RecordingEncoder, loaded
from test_chunking import RECURSIVE
from test_chunking import SOURCE as CHUNK_SOURCE
from test_segmentation import DOCUMENT, one_chapter

from backend.embeddings import (
    EmbeddingService,
    EmbeddingValidationError,
)
from backend.ingestion.chunking import chunk_document, save_chunked_json
from backend.ingestion.contextual import (
    ContextualDocument,
    contextualize_chunked_file,
    save_contextual_json,
)
from backend.ingestion.metadata import SourceFingerprint, SourceMismatchError
from backend.ingestion.schema import InvalidExtractionFileError, text_sha256
from backend.vector_store import ingest as ingest_module
from backend.vector_store import migrations
from backend.vector_store.__main__ import main
from backend.vector_store.ingest import (
    CHUNKED_SOURCE,
    EMPTY_PREPARED_INPUT,
    STANDALONE,
    IngestionError,
    embed_chunks,
    ingest_checkpoint,
    load_checkpoint,
    prepare_checkpoint,
)

pytestmark = pytest.mark.unit

CANARY = "ZEBRA-CANARY-7731"
MARKDOWN = (
    "## Drills\n\n"
    "# 1. TURN AND LUNGE\n\n"
    "The turn and lunge starts in the straddle stance. On count 1 turn left.\n\n"
    "# 2. HIGH JUMPER\n\n"
    "The high jumper starts in the forward leaning stance. Swing and jump.\n\n"
    "# 3. ROWER\n\n"
    "The rower starts in the supine position with arms overhead. Sit up."
)


@dataclasses.dataclass(frozen=True)
class Checkpoint:
    contextual: Path
    chunked: Path
    document: ContextualDocument


def make_checkpoint(
    tmp_path: Path,
    *,
    number: int | None = None,
    markdown: str = MARKDOWN,
    pdf_sha256: str | None = None,
) -> Checkpoint:
    """A chunked + contextual checkpoint pair for a unique synthetic edition."""
    number = number or uuid.uuid4().int % 10**9
    groups = f"{number // 10**6}-{number // 1000 % 1000}-{number % 1000}"
    document_id = f"atp-99-{groups}"  # synthetic, derived from the number
    meta = dataclasses.replace(
        DOCUMENT,
        document_id=document_id,
        publication_number=f"ATP 99-{groups}",
        edition_id=f"{document_id}@2020-10-01",
        source_fingerprint=SourceFingerprint(
            pdf_sha256 or text_sha256(document_id + markdown), False, "supplied-pdf"
        ),
    )
    segmented = one_chapter(markdown)
    segmented = dataclasses.replace(
        segmented,
        document=dataclasses.replace(meta, total_pages=segmented.document.total_pages),
    )
    folder = tmp_path / f"{document_id}-{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    chunked_path = folder / "doc.chunked.json"
    save_chunked_json(chunk_document(segmented, CHUNK_SOURCE, RECURSIVE), chunked_path)
    contextual = contextualize_chunked_file(chunked_path)
    contextual_path = folder / "doc.contextual.json"
    save_contextual_json(contextual, contextual_path)
    return Checkpoint(contextual_path, chunked_path, contextual)


def service(key: str = "bge-small", model=None, **kwargs) -> EmbeddingService:
    return EmbeddingService(loaded(key, model), **kwargs)


def never_load():
    raise AssertionError("the model must not be loaded")


def never_connect():
    raise AssertionError("the database must not be used")


# --- verification ------------------------------------------------------------


def test_trusted_verification_or_an_explicit_opt_out_is_required(tmp_path):
    cp = make_checkpoint(tmp_path)
    other = make_checkpoint(tmp_path)

    with pytest.raises(IngestionError, match="--unverified"):
        load_checkpoint(cp.contextual)
    with pytest.raises(SourceMismatchError):
        load_checkpoint(cp.contextual, chunked_source=other.chunked)

    document, digest, level = load_checkpoint(cp.contextual, chunked_source=cp.chunked)
    assert (document, level) == (cp.document, CHUNKED_SOURCE)
    assert digest == text_sha256(cp.contextual.read_text(encoding="utf-8"))
    assert load_checkpoint(cp.contextual, allow_unverified=True)[2] == STANDALONE


@pytest.mark.parametrize("problem", ["unknown-edition", "no-fingerprint"])
def test_unresolved_editions_are_refused_before_the_model_loads(tmp_path, problem):
    cp = make_checkpoint(tmp_path)
    data = json.loads(cp.contextual.read_text())
    meta = cp.document.document
    if problem == "unknown-edition":
        edition = f"{meta.document_id}@unknown"
        # The validator derives @unknown only without a date and a fingerprint.
        data["document"].update(
            edition_id=edition, publication_date=None, source_fingerprint=None
        )
        data["document"]["provenance"]["edition_id"] = {
            "source": "unresolved",
            "page_number": None,
            "raw": None,
        }
        data["document"]["warnings"] = [
            "edition_id: no publication date or fingerprint available"
        ]
        for chunk in data["chunks"]:
            chunk["edition_id"] = edition
    else:
        data["document"]["source_fingerprint"] = None
    document = ContextualDocument.from_dict(data)

    with pytest.raises(IngestionError, match="unresolved|fingerprint"):
        ingest_module._check_identity(document)


def test_tampered_chunk_text_fails_validation_without_leaking_text(tmp_path, caplog):
    cp = make_checkpoint(tmp_path)
    data = json.loads(cp.contextual.read_text())
    data["chunks"][1]["text"] += f" {CANARY}"  # recorded hashes unchanged
    tampered = tmp_path / "tampered.contextual.json"
    tampered.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(InvalidExtractionFileError):
        ingest_checkpoint(
            tampered, connect=never_connect, load_service=never_load,
            allow_unverified=True,
        )  # fmt: skip
    caplog.set_level(logging.INFO)
    assert main(["ingest", str(tampered), "--unverified"]) == 1
    assert "InvalidExtractionFileError" in caplog.text
    assert CANARY not in caplog.text


# --- eligibility and token budget --------------------------------------------


def test_empty_prepared_input_is_excluded_with_a_reason_and_never_embedded(tmp_path):
    cp = make_checkpoint(tmp_path)
    blank = "  \n "
    chunks = list(cp.document.chunks)
    chunks[1] = dataclasses.replace(
        chunks[1],
        text=blank,
        text_sha256=text_sha256(blank),
        chapter=None,
        whitespace_only=True,
        embedding_text=blank,
        embedding_text_sha256=text_sha256(blank),
        context_chars=0,
    )
    document = dataclasses.replace(cp.document, chunks=tuple(chunks))
    encoder = RecordingEncoder(**FAKE_CONFIG["bge-small"])
    svc = service(model=encoder)

    prepared = prepare_checkpoint(document, "a" * 64, STANDALONE, svc)

    excluded = [p for p in prepared.chunks if not p.eligible]
    assert [(p.chunk.chunk_id, p.exclusion_reason) for p in excluded] == [
        (chunks[1].chunk_id, EMPTY_PREPARED_INPUT)
    ]
    assert len(prepared.chunks) == len(chunks)  # nothing silently dropped
    assert all(p.eligible for p in prepared.chunks if p is not excluded[0])
    with pytest.raises(IngestionError, match="excluded"):
        embed_chunks(svc, excluded, prepared.space_fingerprint)
    assert encoder.calls == []


def test_contents_and_index_chunks_stay_eligible(tmp_path):
    cp = make_checkpoint(tmp_path)
    classes = ("contents", "index", "glossary")
    chunks = tuple(
        dataclasses.replace(chunk, content_class=classes[i % len(classes)])
        for i, chunk in enumerate(cp.document.chunks)
    )
    prepared = prepare_checkpoint(
        dataclasses.replace(cp.document, chunks=chunks), "a" * 64, STANDALONE, service()
    )
    assert all(p.eligible for p in prepared.chunks)


def test_over_budget_chunks_fail_before_any_inference(tmp_path):
    cp = make_checkpoint(tmp_path)
    encoder = RecordingEncoder(**FAKE_CONFIG["bge-small"])
    svc = service(model=encoder, seq_len=12)
    over = [
        c.chunk_id
        for c in cp.document.chunks
        if svc.count_tokens(ingest_module.document_input(c)) > 12
    ]
    assert over  # the fixture has chunks above 12 tokens

    with pytest.raises(IngestionError, match="12-token limit") as info:
        prepare_checkpoint(cp.document, "a" * 64, STANDALONE, svc)
    assert all(chunk_id in str(info.value) for chunk_id in over)
    assert encoder.calls == []


@pytest.mark.parametrize(
    "patch, message",
    [
        ("EMBEDDING_DIMENSIONS", "dimensional"),
        ("DOCUMENT_INPUT", "input preparation"),
    ],
)
def test_unsupported_width_or_input_contract_fails_before_inference(
    tmp_path, monkeypatch, patch, message
):
    cp = make_checkpoint(tmp_path)
    monkeypatch.setattr(ingest_module, patch, 512 if patch[0] == "E" else "raw-text")
    encoder = RecordingEncoder(**FAKE_CONFIG["bge-small"])
    with pytest.raises(IngestionError, match=message):
        prepare_checkpoint(cp.document, "a" * 64, STANDALONE, service(model=encoder))
    assert encoder.calls == []


class BadEncoder(RecordingEncoder):
    def __init__(self, fault: str) -> None:
        super().__init__(**FAKE_CONFIG["bge-small"])
        self.fault = fault

    def encode_document(self, texts, **kwargs):
        vectors = super().encode_document(texts, **kwargs)
        if self.fault == "nan":
            vectors[0, 0] = np.nan
        elif self.fault == "unnormalized":
            vectors = vectors * 2
        elif self.fault == "missing-row":
            vectors = vectors[:-1]
        return vectors


@pytest.mark.parametrize("fault", ["nan", "unnormalized", "missing-row"])
def test_invalid_vectors_are_rejected(tmp_path, fault):
    cp = make_checkpoint(tmp_path)
    svc = service(model=BadEncoder(fault))
    prepared = prepare_checkpoint(cp.document, "a" * 64, STANDALONE, svc)
    with pytest.raises(EmbeddingValidationError):
        embed_chunks(svc, prepared.chunks, prepared.space_fingerprint)


def test_changed_migration_sql_is_refused():
    version, _, sql = migrations.MIGRATIONS[0]
    migrations._check_recorded({version: migrations._sha256(sql)})  # unchanged: ok
    with pytest.raises(migrations.MigrationError, match="different SQL"):
        migrations._check_recorded({version: "0" * 64})
    unknown = migrations.CURRENT_VERSION + 1  # newer than any migration in the code
    with pytest.raises(migrations.MigrationError, match="does not know"):
        migrations._check_recorded({unknown: "0" * 64})


# --- C17: sanitized migration errors -------------------------------------------


def test_migration_database_errors_are_reported_without_details(monkeypatch, caplog):
    import contextlib

    import psycopg

    from backend.vector_store import __main__ as cli

    secret = f"permission denied for schema aft {CANARY}"
    monkeypatch.setattr(cli, "connect", lambda: contextlib.nullcontext(object()))

    def failing_migrate(conn):
        raise psycopg.errors.InsufficientPrivilege(secret)

    monkeypatch.setattr(cli, "migrate", failing_migrate)
    caplog.set_level(logging.INFO)

    assert cli.main(["migrate"]) == 1
    assert "InsufficientPrivilege (SQLSTATE 42501)" in caplog.text
    assert CANARY not in caplog.text and "Traceback" not in caplog.text


# --- C21: NUL characters -----------------------------------------------------------


def _with_nul(document: ContextualDocument, where: str) -> ContextualDocument:
    chunks = list(document.chunks)
    if where == "chunk-text":
        text = chunks[1].text + f"\x00{CANARY}"
        chunks[1] = dataclasses.replace(chunks[1], text=text)
    elif where == "heading-path":
        path = (*chunks[1].heading_path, "BAD\x00HEADING")
        chunks[1] = dataclasses.replace(chunks[1], heading_path=path)
    else:  # a nested metadata key
        meta = document.document
        provenance = {**meta.provenance, "ti\x00tle": meta.provenance["title"]}
        return dataclasses.replace(
            document, document=dataclasses.replace(meta, provenance=provenance)
        )
    return dataclasses.replace(document, chunks=tuple(chunks))


@pytest.mark.parametrize(
    "where, location",
    [
        ("chunk-text", "chunks[1].text"),
        ("heading-path", "chunks[1].heading_path[1]"),
        ("metadata-key", "document.provenance.ti\\x00tle (key)"),
    ],
)
def test_nul_characters_are_refused_by_location_before_inference(
    tmp_path, where, location
):
    cp = make_checkpoint(tmp_path)
    document = _with_nul(cp.document, where)
    encoder = RecordingEncoder(**FAKE_CONFIG["bge-small"])

    with pytest.raises(IngestionError, match="NUL") as info:
        prepare_checkpoint(document, "a" * 64, STANDALONE, service(model=encoder))

    assert location in str(info.value)
    assert CANARY not in str(info.value)
    assert encoder.calls == []


def test_migration_1_is_unchanged_and_migration_2_adds_lexical_search():
    """AFT-016: migration 1 keeps the SHA-256 recorded in existing databases."""
    (v1, _, sql1), (v2, name2, sql2) = migrations.MIGRATIONS
    assert (v1, v2, migrations.CURRENT_VERSION) == (1, 2, 2)
    assert migrations._sha256(sql1) == (
        "02a718a4e668f2bcbad844148ed58b539aeca433c29d5f809309ea989ff037cd"
    )
    assert name2 == "lexical search"
    assert (
        "GENERATED ALWAYS AS (to_tsvector('english'::regconfig, text)) STORED" in sql2
    )
    assert "USING gin (search_vector)" in sql2
