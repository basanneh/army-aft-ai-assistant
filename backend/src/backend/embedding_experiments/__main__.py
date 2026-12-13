"""Command-line runner for the AFT-010 embedding experiments.

Usage (from ``backend/``; the ``embeddings`` dependency group is required)::

    # Token analysis only (loads tokenizers and models, encodes nothing)
    uv run --group embeddings python -m backend.embedding_experiments tokens \\
        --checkpoint ../data/processed/atp-7-22-02.recursive-1000.contextual.json \\
        --output ../data/processed/experiments/aft-010.tokens.json

    # The experiment matrix (full: 11 runs; quick: r03, r04, r07)
    uv run --group embeddings python -m backend.embedding_experiments run \\
        --checkpoint ../data/processed/atp-7-22-02.recursive-1000.contextual.json \\
        --checkpoint ../data/processed/atp-7-22-02.fixed-1000.contextual.json \\
        --checkpoint ../data/processed/atp-7-22-02.sliding-1000-150.contextual.json \\
        --matrix full --offline

Writes REPORT.json and REPORT.md (default under the git-ignored
data/processed/experiments/). ``--save-embeddings`` also writes one
REPORT.<run>.npy per successful run.

Exit codes: 0 on success (a run may still be reported as blocked), 1 on
invalid input, refused output or a failed check, 2 for invalid arguments.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from backend.embedding_experiments.config import MATRICES, ExperimentConfigError

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[4]
    / "data/processed/experiments/aft-010.report.json"
)

logger = logging.getLogger("backend.embedding_experiments")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m backend.embedding_experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "tokens"):
        p = sub.add_parser(name)
        p.add_argument(
            "--checkpoint",
            action="append",
            required=True,
            type=Path,
            help="contextual checkpoint (schema 2.5); repeat per strategy",
        )
        p.add_argument(
            "--queries",
            type=Path,
            default=None,
            help="evaluation query set (default: the packaged queries.v1.json)",
        )
        p.add_argument("--matrix", choices=sorted(MATRICES), default="full")
        p.add_argument(
            "--runs",
            default=None,
            help="comma-separated run ids to keep from the matrix, e.g. r04,r07",
        )
        p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
        p.add_argument("--overwrite", action="store_true")
        p.add_argument(
            "--offline",
            action="store_true",
            help="use only cached model files (no Hub network access)",
        )
        if name == "run":
            p.add_argument("--save-embeddings", action="store_true")
            p.add_argument("--query-repeats", type=int, default=20)
    return parser


def main(argv: Sequence[str] | None = None, *, loader=None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    runs = MATRICES[args.matrix]
    if args.runs is not None:
        wanted = {r.strip() for r in args.runs.split(",") if r.strip()}
        if not wanted:
            logger.error("--runs selects no run ids")
            return 2
        unknown = wanted - {r.run_id for r in runs}
        if unknown:
            logger.error(
                "unknown run ids for matrix %s: %s", args.matrix, sorted(unknown)
            )
            return 2
        runs = tuple(r for r in runs if r.run_id in wanted)
    if not runs:
        logger.error("no runs selected")
        return 2
    if args.command == "run" and args.query_repeats < 1:
        logger.error("--query-repeats must be at least 1")
        return 2

    # Offline mode must be set before any Hugging Face library is imported;
    # the runner imports sentence-transformers lazily, inside load_model.
    from backend.embedding_experiments import runner

    if args.offline:
        runner.apply_offline_mode()
    from backend.embedding_experiments.output import check_outputs, write_outputs
    from backend.embedding_experiments.retrieval import (
        EmbeddingValidationError,
        IncompatibleEmbeddingsError,
        QuerySetError,
    )
    from backend.ingestion.metadata import ProtectedPathError
    from backend.ingestion.pdf_extractor import InvalidExtractionFileError

    save = getattr(args, "save_embeddings", False)
    output = args.output
    protected = [*args.checkpoint, *([args.queries] if args.queries else [])]
    try:
        check_outputs(
            output,
            [r.run_id for r in runs],
            protected=protected,
            overwrite=args.overwrite,
            save_embeddings=save,
        )
        report, vectors = runner.run_experiments(
            args.checkpoint,
            runs,
            queries_path=args.queries or runner.PACKAGE_QUERY_SET,
            offline=args.offline,
            loader=loader or runner.load_model,
            encode=args.command == "run",
            query_repeats=getattr(args, "query_repeats", 20),
        )
        written = write_outputs(report, vectors, output, save_embeddings=save)
    except (
        ProtectedPathError,
        ExperimentConfigError,
        QuerySetError,
        EmbeddingValidationError,
        IncompatibleEmbeddingsError,
        InvalidExtractionFileError,
        RuntimeError,
        OSError,
    ) as error:
        logger.error("%s: %s", type(error).__name__, error)
        return 1
    for path in written:
        logger.info("Wrote %s", path)
    blocked = [
        r["config"]["run_id"] for r in report["runs"] if r["status"] == "blocked"
    ]
    if blocked:
        logger.warning("Blocked (oversized inputs, truncation forbidden): %s", blocked)
    return 0


if __name__ == "__main__":
    sys.exit(main())
