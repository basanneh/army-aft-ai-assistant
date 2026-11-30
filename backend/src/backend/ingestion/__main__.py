"""Command-line interface for PDF extraction.

Usage (from ``backend/``)::

    uv run python -m backend.ingestion INPUT.pdf --output OUTPUT.json
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from backend.ingestion.pdf_extractor import (
    PDFExtractionError,
    extract_pdf,
    save_extraction_json,
)

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> int:
    """Extract a PDF and write the result to JSON. Returns a process exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m backend.ingestion",
        description="Extract per-page text from a PDF and export it to JSON.",
    )
    parser.add_argument("pdf_path", type=Path, help="Path to the input PDF.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Path of the JSON file to write.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        result = extract_pdf(args.pdf_path)
    except PDFExtractionError:
        return 1  # extract_pdf has already logged the reason

    try:
        save_extraction_json(result, args.output)
    except OSError as exc:
        logger.error("Cannot write output JSON %s: %s", args.output, exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
