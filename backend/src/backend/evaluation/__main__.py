"""Retrieval evaluation CLI (AFT-015): development by default, final holdout when authorized.

Usage (from ``backend/``, with the database's PG* variables available)::

    HF_HUB_OFFLINE=1 uv run --group embeddings python -m backend.evaluation run \\
        [--top-k 5] [--depth 20] [--strategy recursive --chunk-size 1000 --overlap 0] \\
        [--model bge-small] [--seq-len 512] [--checkpoint-dir ../data/processed] \\
        [--out ../reports/evaluation]

Evaluates the **development** golden dataset by default; it is the only split
for routine evaluation and tuning. The holdout split is for the approved final
evaluation only and must never be used for iterative tuning or configuration
selection. It requires:

- both ``--split holdout`` and ``--final-holdout`` (otherwise exit 2);
- the locked configuration (``LOCKED_HOLDOUT``: recursive 1000, bge-small at
  512 tokens, top K 10, depth 20; no filters exist in this CLI), checked
  before anything is loaded (exit 2), and the locked embedding space, checked
  after the model loads and before any database work (exit 1);
- split separation (``check_split_separation``) between the development and
  holdout files, checked before the model loads.

``--final-holdout`` is an authorization flag only: it does not enforce a
globally one-time evaluation; that is a process rule.

The collection is resolved from the dataset's edition, the chunking
configuration and the embedding space (never a hard-coded chunk set). With
``--checkpoint-dir``, the provenance chain chunked → segmented → cleaned is
verified against the dataset's text basis.

Writes ``<out>/<name>.json`` (full results) and ``<name>.md`` (summary).

The output directory is checked for writability before any work. Reports are
written Markdown first, then JSON atomically; the JSON file marks a complete
report, and the Markdown file is removed if the JSON cannot be written.

Exit codes: 0 every query scored; 1 a query failed or its evidence is missing,
the collection is incompatible, the splits are not separated, the output
cannot be written, or a database or model error (database errors are logged as
class and SQLSTATE only); 2 invalid arguments or an unlocked holdout
configuration.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import psycopg

from backend.database import DatabaseConfigError, DatabaseConnectionError, connect
from backend.embeddings import (
    DEFAULT_MODEL,
    MODELS,
    EmbeddingConfigError,
    EmbeddingService,
    ModelLoadError,
)
from backend.evaluation.golden import GoldenDatasetError
from backend.evaluation.harness import (
    DEFAULT_DEPTH,
    DEFAULT_K,
    build_report,
    evaluate,
    render_markdown,
    semantic_ranker,
)
from backend.evaluation.mapping import (
    CollectionCompatibilityError,
    check_identity,
    load_chunks,
    map_evidence,
    resolve_collection,
    verify_provenance_chain,
)
from backend.evaluation.metrics import EvaluationInputError
from backend.evaluation.splits import (
    check_split_separation,
    load_development,
    load_holdout,
)
from backend.ingestion.chunking_strategies import ChunkingConfig, ChunkingConfigError
from backend.ingestion.pdf_extractor import write_json_atomic
from backend.ingestion.schema import InvalidExtractionFileError, bounded_text
from backend.retrieval import RetrievalError, SemanticRetriever

logger = logging.getLogger("backend.evaluation")

REPO = Path(__file__).resolve().parents[4]
DEFAULT_OUT = REPO / "reports" / "evaluation"
MAX_DEPTH = 100

# The approved final holdout configuration (AFT-015 step 6), as recorded in the
# git-ignored lock file reports/evaluation/final-holdout-lock-20261222T145248Z.json.
# The space fingerprint covers the model revision, sequence length, contextual
# document input and normalization version.
LOCKED_HOLDOUT = {
    "strategy": "recursive",
    "chunk_size": 1000,
    "overlap": 0,
    "model": "bge-small",
    "seq_len": 512,
    "top_k": 10,
    "depth": 20,
}
LOCKED_SPACE_FINGERPRINT = (
    "d68cd1289ee824165dd5656b94b6583fc34d98c33fd9164b35dd549d081bc972"
)

_EXPECTED = (
    GoldenDatasetError,
    CollectionCompatibilityError,
    EvaluationInputError,
    ChunkingConfigError,
    RetrievalError,
    EmbeddingConfigError,
    ModelLoadError,
    DatabaseConfigError,
    DatabaseConnectionError,
    InvalidExtractionFileError,
    OSError,
    psycopg.Error,
)


def _positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if not 1 <= value <= MAX_DEPTH:
        raise argparse.ArgumentTypeError(f"must be in 1..{MAX_DEPTH}")
    return value


def _describe(error: BaseException) -> str:
    """A log-safe description: database errors are reduced to class and
    SQLSTATE (no server message, parameters, connection details or text)."""
    if isinstance(error, psycopg.Error):
        return (
            f"database error {type(error).__name__} "
            f"(SQLSTATE {getattr(error, 'sqlstate', None)})"
        )
    return bounded_text(str(error), 1000)


def _locked_mismatches(args: argparse.Namespace) -> list[str]:
    actual = {
        "strategy": args.strategy,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "model": args.model,
        "seq_len": 512 if args.seq_len is None else args.seq_len,
        "top_k": args.top_k,
        "depth": args.depth,
    }
    return [
        f"{name}={actual[name]!r} (locked: {value!r})"
        for name, value in LOCKED_HOLDOUT.items()
        if actual[name] != value
    ]


def _check_output(directory: Path) -> None:
    """Fail before any evaluation work if reports cannot be written."""
    directory.mkdir(parents=True, exist_ok=True)
    probe = directory / f".write-probe-{os.getpid()}"
    probe.write_bytes(b"")
    probe.unlink()


def _write_reports(directory: Path, name: str, report: dict) -> None:
    """Markdown first, then the JSON report atomically. The JSON file marks a
    complete report: if it cannot be written, the Markdown file is removed."""
    markdown = directory / f"{name}.md"
    temporary = directory / f".{name}.md.tmp"
    try:
        temporary.write_text(render_markdown(report), encoding="utf-8")
        temporary.replace(markdown)
        write_json_atomic(report, directory / f"{name}.json")
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)
            markdown.unlink(missing_ok=True)
        raise


def _run(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.evaluation run",
        description=(
            "Evaluate retrieval against the golden dataset. The development split "
            "is the default and the only split for routine evaluation and tuning. "
            "The holdout split is for the approved final evaluation only: it "
            "needs both --split holdout and --final-holdout, the locked "
            "configuration (recursive 1000, bge-small at 512 tokens, top K 10, "
            "depth 20, no filters), and must never be used for iterative tuning."
        ),
    )
    parser.add_argument("--top-k", type=_positive, default=DEFAULT_K)
    parser.add_argument("--depth", type=_positive, default=DEFAULT_DEPTH)
    parser.add_argument("--strategy", default="recursive")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=0)
    parser.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory with the chunked and segmented checkpoints, to verify the "
        "provenance chain to the dataset's cleaned checkpoint.",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--split",
        choices=("development", "holdout"),
        default="development",
        help="development (default) for routine evaluation; holdout only "
        "together with --final-holdout and the locked configuration.",
    )
    parser.add_argument(
        "--final-holdout",
        action="store_true",
        help="Confirm the approved final holdout evaluation (requires --split "
        "holdout). This is an authorization flag only: it does not enforce a "
        "globally one-time evaluation.",
    )
    args = parser.parse_args(argv)
    if args.top_k > args.depth:
        parser.error("--top-k must not exceed --depth")
    holdout = args.split == "holdout"
    if holdout != args.final_holdout:
        parser.error("--split holdout and --final-holdout must be given together")
    if holdout and (mismatches := _locked_mismatches(args)):
        parser.error(
            "the final holdout evaluation requires the locked configuration: "
            + "; ".join(mismatches)
        )

    try:
        _check_output(args.out)
        chunking = ChunkingConfig(
            strategy=args.strategy, chunk_size=args.chunk_size, overlap=args.overlap
        )
        if holdout:
            # Structural and separation validation only; nothing is scored yet.
            development, _ = load_development()
            dataset, dataset_sha = load_holdout()
            check_split_separation(development, dataset)
        else:
            dataset, dataset_sha = load_development()
        service = EmbeddingService.load(args.model, seq_len=args.seq_len, offline=True)
        if holdout and service.fingerprint != LOCKED_SPACE_FINGERPRINT:
            raise EvaluationInputError(
                f"embedding space {service.fingerprint[:12]} is not the locked "
                f"space {LOCKED_SPACE_FINGERPRINT[:12]}"
            )
        retriever = SemanticRetriever(service)
        edition = dataset.sources[0].edition_id
        with connect() as conn:
            conn.autocommit = True
            collection = resolve_collection(
                conn,
                edition_id=edition,
                chunking=chunking,
                space_fingerprint=service.fingerprint,
            )
            source = check_identity(dataset, collection)
            provenance = None
            if args.checkpoint_dir is not None:
                stem = source.document_id
                provenance = verify_provenance_chain(
                    source,
                    collection,
                    chunked_path=_chunked_path(args.checkpoint_dir, stem, chunking),
                    segmented_path=args.checkpoint_dir / f"{stem}.segmented.json",
                )
            evidence = map_evidence(
                dataset, collection, load_chunks(conn, collection.chunk_set_id)
            )
            run = evaluate(
                dataset,
                semantic_ranker(
                    retriever, chunk_set_id=collection.chunk_set_id, conn=conn
                ),
                evidence,
                k=args.top_k,
                depth=args.depth,
                allow_holdout=holdout,
            )
        report = build_report(
            run,
            dataset=dataset,
            dataset_sha256=dataset_sha,
            evidence=evidence,
            provenance=provenance,
            model={
                "model_id": service.space.model_id,
                "revision": service.space.revision,
                "dimensions": service.space.dimensions,
                "seq_len": service.space.seq_len,
                "document_input": service.space.document_input,
                "normalization_version": service.space.normalization_version,
                "space_fingerprint": service.fingerprint,
            },
        )
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        name = (
            f"{dataset.dataset_id}-{collection.chunking_config_id[:8]}-"
            f"{service.fingerprint[:8]}-k{args.top_k}-{stamp}"
        )
        _write_reports(args.out, name, report)
    except _EXPECTED as error:
        logger.error("%s: %s", type(error).__name__, _describe(error))
        return 1

    failed = (
        report["classes"]["retrieval_error"]["count"]
        + report["classes"]["evidence_missing_from_collection"]["count"]
    )
    logger.info("Wrote %s.{json,md} to %s", name, args.out)
    print(render_markdown(report))
    return 1 if failed else 0


def _chunked_path(directory: Path, stem: str, chunking: ChunkingConfig) -> Path:
    label = {
        "recursive": f"recursive-{chunking.chunk_size}",
        "fixed": f"fixed-{chunking.chunk_size}",
        "sliding": f"sliding-{chunking.chunk_size}-{chunking.overlap}",
    }[chunking.strategy]
    return directory / f"{stem}.{label}.chunked.json"


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if not argv or argv[0] != "run":
        print("usage: python -m backend.evaluation run [options]", file=sys.stderr)
        return 2
    return _run(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
