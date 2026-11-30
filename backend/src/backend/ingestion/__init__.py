"""Document ingestion: turning source publications into structured data."""

from backend.ingestion.pdf_extractor import (
    SCHEMA_VERSION,
    ExtractionResult,
    ExtractorInfo,
    InvalidPDFError,
    LayoutBox,
    PageText,
    PDFExtractionError,
    PDFNotFoundError,
    TocItem,
    extract_pdf,
    save_extraction_json,
)

__all__ = [
    "SCHEMA_VERSION",
    "ExtractionResult",
    "ExtractorInfo",
    "InvalidPDFError",
    "LayoutBox",
    "PDFExtractionError",
    "PDFNotFoundError",
    "PageText",
    "TocItem",
    "extract_pdf",
    "save_extraction_json",
]
