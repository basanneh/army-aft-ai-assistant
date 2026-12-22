"""Development retrieval evaluation (AFT-015, step 3).

Usage (from ``backend/``, with the database's PG* variables available)::

    HF_HUB_OFFLINE=1 uv run --group embeddings python -m backend.evaluation run \\
        [--top-k 5] [--depth 20] [--strategy recursive --chunk-size 1000 --overlap 0] \\
        [--model bge-small] [--seq-len 512] [--checkpoint-dir ../data/processed] \\
        [--out ../reports/evaluation]

Evaluates the **development** golden dataset by default. The holdout split is
for the separately approved final evaluation only: it needs both
``--split holdout`` and ``--final-holdout`` (otherwise exit 2, before any model
or database work) and must never be used for tuning or configuration
selection.

The collection is resolved from the dataset's edition, the chunking
configuration and the embedding space (never a hard-coded chunk set). With
``--checkpoint-dir``, the provenance chain chunked → segmented → cleaned is
verified against the dataset's text basis.

Writes ``<out>/<name>.json`` (full results) and ``<name>.md`` (summary).

Exit codes: 0 every query scored; 1 a query failed or its evidence is missing,
or the collection is incompatible, or a database or model error; 2 invalid
arguments.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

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
from backend.evaluation.splits import load_development, load_holdout
from backend.ingestion.chunking_strategies import ChunkingConfig, ChunkingConfigError
from backend.ingestion.schema import InvalidExtractionFileError, bounded_text
from backend.retrieval import RetrievalError, SemanticRetriever

logger = logging.getLogger("backend.evaluation")

REPO = Path(__file__).resolve().parents[4]
DEFAULT_OUT = REPO / "reports" / "evaluation"
MAX_DEPTH = 100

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
)


def _positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if not 1 <= value <= MAX_DEPTH:
        raise argparse.ArgumentTypeError(f"must be in 1..{MAX_DEPTH}")
    return value


def _run(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.evaluation run",
        description="Evaluate retrieval on the development golden dataset.",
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
        "--split", choices=("development", "holdout"), default="development"
    )
    parser.add_argument(
        "--final-holdout",
        action="store_true",
        help="Confirm the approved final holdout evaluation (with --split holdout).",
    )
    args = parser.parse_args(argv)
    if args.top_k > args.depth:
        parser.error("--top-k must not exceed --depth")
    holdout = args.split == "holdout"
    if holdout != args.final_holdout:
        parser.error("--split holdout and --final-holdout must be given together")

    try:
        chunking = ChunkingConfig(
            strategy=args.strategy, chunk_size=args.chunk_size, overlap=args.overlap
        )
        dataset, dataset_sha = load_holdout() if holdout else load_development()
        service = EmbeddingService.load(args.model, seq_len=args.seq_len, offline=True)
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
    except _EXPECTED as error:
        logger.error("%s: %s", type(error).__name__, bounded_text(str(error), 1000))
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    name = (
        f"{dataset.dataset_id}-{collection.chunking_config_id[:8]}-"
        f"{service.fingerprint[:8]}-k{args.top_k}-{stamp}"
    )
    (args.out / f"{name}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / f"{name}.md").write_text(render_markdown(report), encoding="utf-8")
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
