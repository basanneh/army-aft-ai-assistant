"""Command-line interface for PDF extraction and metadata enrichment.

Usage (from ``backend/``)::

    # Extract (AFT-003)
    uv run python -m backend.ingestion INPUT.pdf --output OUTPUT.json

    # Extract, then enrich in the same run (writes OUTPUT.enriched.json too)
    uv run python -m backend.ingestion INPUT.pdf --output OUTPUT.json --enrich

    # Enrich an existing extraction without re-extracting (AFT-004)
    uv run python -m backend.ingestion enrich OUTPUT.json --pdf INPUT.pdf \\
        --output OUTPUT.enriched.json

Exit codes: 0 on success, 1 on invalid input or failure. Missing metadata only
produces warnings.
"""

import argparse
import contextlib
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from backend.ingestion.metadata import (
    MetadataOverrideError,
    ProtectedPathError,
    SourceMismatchError,
    enrich,
    ensure_distinct_paths,
    merge_source_url,
    parse_override_args,
    save_enriched_json,
    sha256_file,
    validate_overrides,
)
from backend.ingestion.pdf_extractor import (
    PDFExtractionError,
    extract_pdf,
    load_extraction_json,
    save_extraction_json,
)
from backend.ingestion.schema import SchemaValidationError

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. Returns a process exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "enrich":
        return _enrich_command(args[1:])
    return _extract_command(args)


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _add_metadata_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source-url", help="URL the PDF was obtained from (recorded as-is)."
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="FIELD=VALUE",
        help="Set a metadata field explicitly (repeatable), e.g. "
        "publication_date='1 October 2020'.",
    )


def _enriched_path_for(output: Path) -> Path:
    """``out.json`` -> ``out.enriched.json`` (same directory)."""
    return output.with_name(f"{output.stem}.enriched.json")


def _extract_command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.ingestion",
        description="Extract per-page Markdown from a PDF and export it to JSON. "
        "Use 'python -m backend.ingestion enrich --help' to enrich an existing "
        "extraction.",
    )
    parser.add_argument("pdf_path", type=Path, help="Path to the input PDF.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Path of the JSON file to write.",
    )
    parser.add_argument(
        "--enrich",
        action="store_true",
        help="Also write metadata-enriched JSON to OUTPUT.enriched.json.",
    )
    _add_metadata_options(parser)
    args = parser.parse_args(argv)
    if not args.enrich and (args.source_url or args.override):
        parser.error("--source-url and --override require --enrich")

    _configure_logging()

    # Validate everything cheap before the (slow) extraction.
    enriched_path = _enriched_path_for(args.output) if args.enrich else None
    try:
        ensure_distinct_paths(args.output, [args.pdf_path])
        overrides = parse_override_args(args.override)
        if enriched_path is not None:
            ensure_distinct_paths(enriched_path, [args.output, args.pdf_path])
            validate_overrides(merge_source_url(overrides, args.source_url))
    except (ProtectedPathError, MetadataOverrideError) as exc:
        logger.error("%s", exc)
        return 1

    # Same-run integrity: hash before extracting; enrich() re-hashes and fails if
    # the file changed in between. (If the PDF is unreadable, extraction below
    # reports it.)
    pre_extraction_sha256 = None
    if enriched_path is not None:
        with contextlib.suppress(OSError):
            pre_extraction_sha256 = sha256_file(args.pdf_path)

    try:
        result = extract_pdf(args.pdf_path)
    except PDFExtractionError:
        return 1  # extract_pdf has already logged the reason

    try:
        save_extraction_json(result, args.output)
    except (OSError, SchemaValidationError) as exc:
        logger.error("Cannot write output JSON %s: %s", args.output, exc)
        return 1

    if enriched_path is None:
        return 0
    try:
        enriched = enrich(
            result,
            args.pdf_path,
            source_url=args.source_url,
            overrides=overrides,
            pre_extraction_sha256=pre_extraction_sha256,
        )
        save_enriched_json(
            enriched, enriched_path, protected=[args.output, args.pdf_path]
        )
    except (
        MetadataOverrideError,
        SourceMismatchError,
        ProtectedPathError,
        SchemaValidationError,
    ) as exc:
        logger.error("%s", exc)
        return 1
    except OSError as exc:
        logger.error("Cannot write enriched JSON %s: %s", enriched_path, exc)
        return 1
    return 0


def _enrich_command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.ingestion enrich",
        description="Enrich an existing extraction JSON with document and page "
        "metadata. The extraction is not re-run and its file is never modified.",
    )
    parser.add_argument(
        "extraction_json", type=Path, help="Extraction JSON (schema 2.0 or 2.1)."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        help="The source PDF, used for the SHA-256 fingerprint (optional).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Path of the enriched JSON file to write.",
    )
    _add_metadata_options(parser)
    args = parser.parse_args(argv)

    _configure_logging()
    protected = [args.extraction_json, args.pdf]
    try:
        ensure_distinct_paths(args.output, protected)
        overrides = parse_override_args(args.override)
        result = load_extraction_json(args.extraction_json)
        enriched = enrich(
            result, args.pdf, source_url=args.source_url, overrides=overrides
        )
        save_enriched_json(enriched, args.output, protected=protected)
    except (
        ProtectedPathError,
        MetadataOverrideError,
        SchemaValidationError,  # includes InvalidExtractionFileError (loading)
        SourceMismatchError,
    ) as exc:
        logger.error("%s", exc)
        return 1
    except OSError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
