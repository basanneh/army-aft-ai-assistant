"""Command-line interface for PDF extraction, enrichment, cleaning, segmentation,
chunking and chunk contextualization.

Usage (from ``backend/``)::

    # Extract (AFT-003)
    uv run python -m backend.ingestion INPUT.pdf --output OUTPUT.json

    # Extract, then enrich in the same run (writes OUTPUT.enriched.json too)
    uv run python -m backend.ingestion INPUT.pdf --output OUTPUT.json --enrich

    # Enrich an existing extraction without re-extracting (AFT-004)
    uv run python -m backend.ingestion enrich OUTPUT.json --pdf INPUT.pdf \\
        --output OUTPUT.enriched.json

    # Clean an enriched checkpoint into a separate cleaned checkpoint (AFT-006)
    uv run python -m backend.ingestion clean OUTPUT.enriched.json \\
        --output OUTPUT.cleaned.json

    # Segment a cleaned checkpoint into hierarchical sections (AFT-007)
    uv run python -m backend.ingestion segment OUTPUT.cleaned.json \\
        --output OUTPUT.segmented.json

    # Chunk a segmented checkpoint, section by section (AFT-008)
    uv run python -m backend.ingestion chunk OUTPUT.segmented.json \\
        --output OUTPUT.recursive-1000.chunked.json \\
        [--strategy recursive|fixed|sliding] [--chunk-size 1000] [--overlap CHARS]

    # Add chunk metadata and contextual embedding text (AFT-009)
    uv run python -m backend.ingestion contextualize \\
        OUTPUT.recursive-1000.chunked.json \\
        --output OUTPUT.recursive-1000.contextual.json

Exit codes: 0 on success, 1 on invalid input or failure, 2 for invalid
command-line arguments (argparse's convention, also used for an invalid
chunking configuration). Missing metadata only produces warnings.
"""

import argparse
import contextlib
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from backend.ingestion.chunking import (
    ChunkingLimitError,
    chunk_segmented_file,
    save_chunked_json,
)
from backend.ingestion.chunking_strategies import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    DEFAULT_STRATEGY,
    STRATEGIES,
    ChunkingConfig,
    ChunkingConfigError,
)
from backend.ingestion.cleaning import (
    check_output_path,
    clean_enriched_file,
    save_cleaned_json,
)
from backend.ingestion.contextual import (
    contextualize_chunked_file,
    save_contextual_json,
)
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
    PDFDependencyError,
    PDFExtractionError,
    extract_pdf,
    load_extraction_json,
    save_extraction_json,
)
from backend.ingestion.schema import (
    CHUNKED_SCHEMA_VERSION,
    CONTEXTUAL_SCHEMA_VERSION,
    SEGMENTED_SCHEMA_VERSION,
    SchemaValidationError,
)
from backend.ingestion.segmentation import save_segmented_json, segment_cleaned_file

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. Returns a process exit code."""
    try:
        return _dispatch(list(sys.argv[1:] if argv is None else argv))
    except PDFDependencyError as exc:  # the "pdf" dependency group is missing
        logger.error("%s", exc)
        return 1


def _dispatch(args: list[str]) -> int:
    if args and args[0] == "enrich":
        return _enrich_command(args[1:])
    if args and args[0] == "clean":
        return _clean_command(args[1:])
    if args and args[0] == "segment":
        return _segment_command(args[1:])
    if args and args[0] == "chunk":
        return _chunk_command(args[1:])
    if args and args[0] == "contextualize":
        return _contextualize_command(args[1:])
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


def _clean_command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.ingestion clean",
        description="Clean the page Markdown of an enriched checkpoint (schema 2.1) "
        "into a separate cleaned checkpoint (schema 2.2). The input is never "
        "modified; an existing file is replaced only with --overwrite and only if "
        "it is already a cleaned checkpoint.",
    )
    parser.add_argument(
        "enriched_json", type=Path, help="Enriched checkpoint (schema 2.1)."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Path of the cleaned JSON file to write (e.g. NAME.cleaned.json).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace OUTPUT if it is an existing cleaned checkpoint.",
    )
    parser.add_argument(
        "--protect",
        type=Path,
        action="append",
        default=[],
        metavar="PATH",
        help="Another file OUTPUT must never be, e.g. the extraction JSON or the "
        "PDF (repeatable). The input is always protected.",
    )
    args = parser.parse_args(argv)

    _configure_logging()
    protected = [args.enriched_json, *args.protect]
    try:
        # Checked before the work and again (by save_cleaned_json) before writing.
        check_output_path(args.output, protected=protected, overwrite=args.overwrite)
        cleaned = clean_enriched_file(args.enriched_json)
        save_cleaned_json(
            cleaned, args.output, protected=protected, overwrite=args.overwrite
        )
    except (ProtectedPathError, SchemaValidationError) as exc:
        logger.error("%s", exc)
        return 1
    except OSError as exc:
        logger.error("%s", exc)
        return 1
    return 0


def _segment_command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.ingestion segment",
        description="Segment the page Markdown of a cleaned checkpoint (schema 2.2) "
        "into hierarchical sections in a separate segmented checkpoint (schema "
        "2.3). The input is never modified; an existing file is replaced only "
        "with --overwrite and only if it is already a segmented checkpoint.",
    )
    parser.add_argument(
        "cleaned_json", type=Path, help="Cleaned checkpoint (schema 2.2)."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Path of the segmented JSON file to write (e.g. NAME.segmented.json).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace OUTPUT if it is an existing segmented checkpoint.",
    )
    parser.add_argument(
        "--protect",
        type=Path,
        action="append",
        default=[],
        metavar="PATH",
        help="Another file OUTPUT must never be, e.g. the enriched JSON or the PDF "
        "(repeatable). The input is always protected.",
    )
    args = parser.parse_args(argv)

    _configure_logging()
    protected = [args.cleaned_json, *args.protect]
    try:
        # Checked before the work and again (by save_segmented_json) before writing.
        check_output_path(
            args.output,
            protected=protected,
            overwrite=args.overwrite,
            schema_version=SEGMENTED_SCHEMA_VERSION,
        )
        segmented = segment_cleaned_file(args.cleaned_json)
        save_segmented_json(
            segmented, args.output, protected=protected, overwrite=args.overwrite
        )
    except (ProtectedPathError, SchemaValidationError, OSError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


_ESCAPES = {"n": "\n", "t": "\t", "\\": "\\"}


def _separator(value: str) -> str:
    """``--separator`` value: only the escapes \\n, \\t and \\\\ are decoded."""
    result: list[str] = []
    characters = iter(value)
    for character in characters:
        if character != "\\":
            result.append(character)
            continue
        escaped = next(characters, "")
        if escaped not in _ESCAPES:
            raise argparse.ArgumentTypeError(
                f"unsupported escape \\{escaped} (use \\n, \\t or \\\\)"
            )
        result.append(_ESCAPES[escaped])
    return "".join(result)


def _chunk_command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.ingestion chunk",
        description="Chunk every section of a segmented checkpoint (schema 2.3) "
        "into a separate chunked checkpoint (schema 2.4). Sizes are characters "
        "(Unicode code points), not tokens. The input is never modified; an "
        "existing file is replaced only with --overwrite and only if it is "
        "already a chunked checkpoint.",
    )
    parser.add_argument(
        "segmented_json", type=Path, help="Segmented checkpoint (schema 2.3)."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Path of the chunked JSON file to write "
        "(e.g. NAME.recursive-1000.chunked.json).",
    )
    parser.add_argument(
        "--strategy", choices=STRATEGIES, default=DEFAULT_STRATEGY,
        help=f"Chunking strategy (default: {DEFAULT_STRATEGY}).",
    )  # fmt: skip
    parser.add_argument(
        "--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, metavar="CHARS",
        help=f"Maximum chunk length in characters (default: {DEFAULT_CHUNK_SIZE}).",
    )  # fmt: skip
    parser.add_argument(
        "--overlap", type=int, default=None, metavar="CHARS",
        help="Characters shared by consecutive chunks: required for sliding "
        "(1..chunk-size/2); must be 0 or omitted for fixed and recursive.",
    )  # fmt: skip
    parser.add_argument(
        "--separator", type=_separator, action="append", metavar="SEP",
        help="Recursive separator, in priority order (repeatable; escapes \\n, "
        "\\t, \\\\). Default: \\n\\n, \\n, '. ', ' '.",
    )  # fmt: skip
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace OUTPUT if it is an existing chunked checkpoint.",
    )
    parser.add_argument(
        "--protect",
        type=Path,
        action="append",
        default=[],
        metavar="PATH",
        help="Another file OUTPUT must never be (repeatable). The input is "
        "always protected.",
    )
    args = parser.parse_args(argv)
    if args.overlap is None:
        if args.strategy == "sliding":
            parser.error("--strategy sliding requires --overlap (1..chunk-size/2)")
        args.overlap = DEFAULT_OVERLAP
    try:
        config = ChunkingConfig(
            strategy=args.strategy,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            separators=tuple(args.separator) if args.separator else None,
        )
    except ChunkingConfigError as exc:
        parser.error(str(exc))  # exits with code 2

    _configure_logging()
    protected = [args.segmented_json, *args.protect]
    try:
        # Checked before the work and again (by save_chunked_json) before writing.
        check_output_path(
            args.output,
            protected=protected,
            overwrite=args.overwrite,
            schema_version=CHUNKED_SCHEMA_VERSION,
        )
        chunked = chunk_segmented_file(args.segmented_json, config)
        save_chunked_json(
            chunked, args.output, protected=protected, overwrite=args.overwrite
        )
    except (
        ProtectedPathError,
        SchemaValidationError,
        ChunkingLimitError,
        OSError,
    ) as exc:
        logger.error("%s", exc)
        return 1
    return 0


def _contextualize_command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.ingestion contextualize",
        description="Attach document, page, section and retrieval metadata and a "
        "deterministic contextual embedding text to every chunk of a chunked "
        "checkpoint (schema 2.4), in a separate contextual checkpoint (schema "
        "2.5). Chunk identifiers, text and page spans are unchanged. The input "
        "is never modified; an existing file is replaced only with --overwrite "
        "and only if it is already a contextual checkpoint.",
    )
    parser.add_argument(
        "chunked_json", type=Path, help="Chunked checkpoint (schema 2.4)."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Path of the contextual JSON file to write "
        "(e.g. NAME.recursive-1000.contextual.json).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace OUTPUT if it is an existing contextual checkpoint.",
    )
    parser.add_argument(
        "--protect",
        type=Path,
        action="append",
        default=[],
        metavar="PATH",
        help="Another file OUTPUT must never be (repeatable). The input is "
        "always protected.",
    )
    args = parser.parse_args(argv)

    _configure_logging()
    protected = [args.chunked_json, *args.protect]
    try:
        # Checked before the work and again (by save_contextual_json) before writing.
        check_output_path(
            args.output,
            protected=protected,
            overwrite=args.overwrite,
            schema_version=CONTEXTUAL_SCHEMA_VERSION,
        )
        contextual = contextualize_chunked_file(args.chunked_json)
        save_contextual_json(
            contextual, args.output, protected=protected, overwrite=args.overwrite
        )
    except (
        ProtectedPathError,
        SchemaValidationError,
        ChunkingLimitError,
        OSError,
    ) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
