"""Extract per-page text from PDF publications using PyMuPDF.

This module is the first stage of the ingestion pipeline. It turns a PDF into an
ordered sequence of pages, each tagged with its physical 1-based page number, so
later stages (cleaning, chunking, embedding) can always cite the source page.

Text is returned exactly as PyMuPDF extracts it. No cleaning or normalization is
applied here. The command-line interface lives in ``backend.ingestion.__main__``.
"""

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

logger = logging.getLogger(__name__)

# Exceptions PyMuPDF can raise while parsing. High-level ``pymupdf`` errors
# (FileDataError, ...) derive from RuntimeError, but the low-level MuPDF
# bindings raise ``FzErrorBase`` subclasses, which derive directly from Exception.
_PYMUPDF_ERRORS: tuple[type[Exception], ...] = (
    RuntimeError,
    pymupdf.mupdf.FzErrorBase,
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PageText:
    """Raw text extracted from a single PDF page."""

    page_number: int
    """Physical page number, starting at 1."""

    text: str
    """Text exactly as returned by PyMuPDF (not stripped or cleaned)."""

    @property
    def is_blank(self) -> bool:
        """True when the page has no extractable text (only whitespace or nothing)."""
        return not self.text.strip()


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Text extracted from every page of one PDF document, in page order."""

    filename: str
    total_pages: int
    pages: tuple[PageText, ...]

    @property
    def blank_page_numbers(self) -> list[int]:
        """Page numbers of pages without extractable text."""
        return [page.page_number for page in self.pages if page.is_blank]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict in the documented export format."""
        return {
            "filename": self.filename,
            "total_pages": self.total_pages,
            "pages": [
                {"page_number": page.page_number, "text": page.text}
                for page in self.pages
            ],
        }


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PDFExtractionError(Exception):
    """Base class for all PDF extraction failures."""


class PDFNotFoundError(PDFExtractionError, FileNotFoundError):
    """The PDF path does not exist or is not a regular file."""


class InvalidPDFError(PDFExtractionError):
    """The file is not a readable PDF (corrupted, empty, non-PDF, or encrypted)."""


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def extract_pdf(pdf_path: str | Path) -> ExtractionResult:
    """Extract text from every page of a PDF.

    Args:
        pdf_path: Path to a local PDF file.

    Returns:
        An ``ExtractionResult`` whose pages are in physical order and numbered
        from 1.

    Raises:
        PDFNotFoundError: The path does not exist or is not a file.
        PDFExtractionError: The file exists but cannot be read (permissions).
        InvalidPDFError: The file cannot be parsed as a PDF, is encrypted, or a
            page fails to extract.
    """
    path = Path(pdf_path)
    logger.info("Starting PDF extraction: %s", path)

    # Check up front: PyMuPDF raises its own ``pymupdf.FileNotFoundError``,
    # which is *not* a subclass of the built-in ``FileNotFoundError``.
    if not path.is_file():
        logger.error("PDF not found or not a file: %s", path)
        raise PDFNotFoundError(f"PDF not found or not a file: {path}")

    # PyMuPDF reports an unreadable file as FileDataError, which would be
    # misreported as "corrupted". Check readability explicitly first.
    if not os.access(path, os.R_OK):
        logger.error("PDF is not readable (permission denied): %s", path)
        raise PDFExtractionError(f"PDF is not readable (permission denied): {path}")

    try:
        # filetype="pdf" forces PDF parsing. Without it PyMuPDF would happily
        # open e.g. a .txt file as a one-page "document".
        doc = pymupdf.open(path, filetype="pdf")
    except pymupdf.FileNotFoundError as exc:  # file removed after the check above
        logger.error("PDF not found: %s", path)
        raise PDFNotFoundError(f"PDF not found: {path}") from exc
    except pymupdf.FileDataError as exc:  # includes pymupdf.EmptyFileError
        logger.error("Invalid or corrupted PDF: %s (%s)", path, exc)
        raise InvalidPDFError(f"Invalid or corrupted PDF: {path}") from exc

    with doc:
        if doc.needs_pass:
            logger.error("Encrypted PDF is not supported: %s", path)
            raise InvalidPDFError(f"PDF is encrypted and cannot be read: {path}")

        pages = tuple(
            _extract_page(doc, index, path) for index in range(doc.page_count)
        )
        result = ExtractionResult(
            filename=path.name,
            total_pages=doc.page_count,
            pages=pages,
        )

    blank = result.blank_page_numbers
    if blank:
        logger.warning(
            "%s: %d page(s) with no extractable text: %s",
            result.filename,
            len(blank),
            blank,
        )
    logger.info(
        "Finished PDF extraction: %s (%d pages, %d blank)",
        result.filename,
        result.total_pages,
        len(blank),
    )
    return result


def _extract_page(doc: pymupdf.Document, index: int, path: Path) -> PageText:
    """Load and extract one page, converting PyMuPDF failures into ``InvalidPDFError``.

    Both loading (a broken page tree) and text extraction (a damaged content
    stream) are guarded. A single unreadable page fails the whole document. A
    silently partial result would break page-accurate citations downstream.
    """
    page_number = index + 1  # PyMuPDF is 0-based; citations are 1-based.
    try:
        text = doc.load_page(index).get_text("text")
    except _PYMUPDF_ERRORS as exc:
        logger.error("Failed to extract page %d of %s: %s", page_number, path, exc)
        raise InvalidPDFError(
            f"Failed to extract page {page_number} of {path}"
        ) from exc
    return PageText(page_number=page_number, text=text)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def save_extraction_json(result: ExtractionResult, output_path: str | Path) -> Path:
    """Write an extraction result to a UTF-8 JSON file.

    Parent directories are created if needed. Non-ASCII characters are written
    as-is (``ensure_ascii=False``) so the file stays human-readable. The file is
    written to a temporary sibling and then atomically renamed, so a failure
    never leaves a truncated JSON file at ``output_path``.

    Returns:
        The path the JSON was written to.

    Raises:
        OSError: The output location cannot be created or written.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        tmp_path.write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(path)  # atomic on POSIX and Windows (same filesystem)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        raise
    logger.info("Wrote extraction JSON: %s", path)
    return path
