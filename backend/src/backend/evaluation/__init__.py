"""Retrieval evaluation (AFT-015).

Step 1: the golden dataset schema (``backend.evaluation.golden``). Metrics and
the evaluation harness are later steps.
"""

from backend.evaluation.golden import (
    CATEGORIES,
    DIFFICULTIES,
    GOLDEN_SCHEMA_VERSION,
    RELEVANCE,
    SPLITS,
    EvidenceRequirement,
    EvidenceSegment,
    EvidenceSpan,
    GoldenDataset,
    GoldenDatasetError,
    GoldenQuery,
    Review,
    SourceDocument,
    SourceText,
    TextBasis,
    load_golden_dataset,
    normalized_query,
    source_text_from_cleaned_file,
    validate_golden_dataset,
    verify_against_cleaned_files,
    verify_evidence,
)

__all__ = [
    "CATEGORIES",
    "DIFFICULTIES",
    "GOLDEN_SCHEMA_VERSION",
    "RELEVANCE",
    "SPLITS",
    "EvidenceRequirement",
    "EvidenceSegment",
    "EvidenceSpan",
    "GoldenDataset",
    "GoldenDatasetError",
    "GoldenQuery",
    "Review",
    "SourceDocument",
    "SourceText",
    "TextBasis",
    "load_golden_dataset",
    "normalized_query",
    "source_text_from_cleaned_file",
    "validate_golden_dataset",
    "verify_against_cleaned_files",
    "verify_evidence",
]
