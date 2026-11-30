"""Document ingestion: turning source publications into structured data."""

from backend.ingestion.pdf_extractor import (
    ExtractionResult,
    InvalidPDFError,
    PageText,
    PDFExtractionError,
    PDFNotFoundError,
    extract_pdf,
    save_extraction_json,
)

__all__ = [
    "ExtractionResult",
    "InvalidPDFError",
    "PDFExtractionError",
    "PDFNotFoundError",
    "PageText",
    "extract_pdf",
    "save_extraction_json",
]
