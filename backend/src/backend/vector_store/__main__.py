"""Command-line interface for vector storage (AFT-013).

Usage (from ``backend/``, with the PG* variables of ``../.env`` loaded)::

    uv run python -m backend.vector_store migrate

    uv run --group embeddings python -m backend.vector_store ingest \\
        CHECKPOINT.contextual.json --chunked CHECKPOINT.chunked.json \\
        [--model bge-small] [--seq-len 512] [--batch-size 16] [--json]

    # Standalone validation only (recorded as such):
    ... ingest CHECKPOINT.contextual.json --unverified

The model is loaded offline from the local Hugging Face cache. Output and
logs contain counts, identifiers, hashes and timings only: never chunk text,
passwords or connection strings. Errors are reduced to their category and a
bounded message.

Exit codes: 0 on success, 1 on invalid input, a conflict, a database or model
error, 2 for invalid command-line arguments.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from backend.database import DatabaseConfigError, DatabaseConnectionError, connect
from backend.embeddings import (
    DEFAULT_MODEL,
    MODELS,
    EmbeddingConfigError,
    EmbeddingInputError,
    EmbeddingService,
    EmbeddingValidationError,
    ModelLoadError,
)
from backend.ingestion.metadata import SourceMismatchError
from backend.ingestion.schema import InvalidExtractionFileError, bounded_text
from backend.vector_store.ingest import IngestionError, _sanitized, ingest_checkpoint
from backend.vector_store.migrations import CURRENT_VERSION, MigrationError, migrate

logger = logging.getLogger("backend.vector_store")

_EXPECTED_ERRORS = (
    IngestionError,
    MigrationError,
    InvalidExtractionFileError,
    SourceMismatchError,
    EmbeddingInputError,
    EmbeddingConfigError,
    EmbeddingValidationError,
    ModelLoadError,
    DatabaseConfigError,
    DatabaseConnectionError,
    OSError,
)


def _fail(error: Exception) -> int:
    logger.error("%s: %s", type(error).__name__, bounded_text(str(error), 1000))
    return 1


def _migrate(argv: Sequence[str]) -> int:
    argparse.ArgumentParser(
        prog="python -m backend.vector_store migrate",
        description="Apply pending schema migrations to schema aft (idempotent).",
    ).parse_args(argv)
    try:
        with connect() as conn, _sanitized():  # class and SQLSTATE only
            applied = migrate(conn)
    except _EXPECTED_ERRORS as error:
        return _fail(error)
    logger.info(
        "Schema at version %d (applied now: %s)", CURRENT_VERSION, applied or "none"
    )
    return 0


def _ingest(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.vector_store ingest",
        description="Validate a contextual checkpoint (schema 2.5) and store its "
        "chunks and embeddings. Existing matching rows are skipped; conflicts "
        "stop the run without changing stored data.",
    )
    parser.add_argument("checkpoint", type=Path, help="Contextual checkpoint (2.5).")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--chunked",
        type=Path,
        help="The chunked checkpoint (2.4) it was made from: trusted verification.",
    )
    source.add_argument(
        "--unverified",
        action="store_true",
        help="Standalone validation only (recorded as 'standalone').",
    )
    parser.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--json", action="store_true", help="Print the report as JSON.")
    args = parser.parse_args(argv)

    def load_service() -> EmbeddingService:
        return EmbeddingService.load(
            args.model, seq_len=args.seq_len, batch_size=args.batch_size, offline=True
        )

    try:
        report = ingest_checkpoint(
            args.checkpoint,
            connect=connect,
            load_service=load_service,
            chunked_source=args.chunked,
            allow_unverified=args.unverified,
        )
    except _EXPECTED_ERRORS as error:
        return _fail(error)
    data = report.to_dict()
    if args.json:
        print(json.dumps(data, indent=2, sort_keys=True))
    else:
        for key, value in data.items():
            if key == "excluded_chunks":
                value = f"{len(value)} {sorted(value.items())[:10]}"
            elif key == "seconds":
                value = ", ".join(f"{k} {v:.2f}" for k, v in value.items())
            print(f"{key:24} {value}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    commands = {"migrate": _migrate, "ingest": _ingest}
    if not argv or argv[0] not in commands:
        print(
            "usage: python -m backend.vector_store {migrate,ingest} ...",
            file=sys.stderr,
        )
        return 2
    return commands[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main())
