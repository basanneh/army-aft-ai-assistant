"""Retrieval evaluation (AFT-015).

Step 1: the golden dataset schema (``backend.evaluation.golden``).
Step 2: the v1 development and holdout datasets (``backend.evaluation.splits``;
the holdout split is for final evaluation only). Metrics and the evaluation
harness are later steps.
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
from backend.evaluation.splits import (
    DEVELOPMENT_PATH,
    HOLDOUT_PATH,
    check_split_separation,
    load_development,
    load_holdout,
)

__all__ = [
    "CATEGORIES",
    "DEVELOPMENT_PATH",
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
    "HOLDOUT_PATH",
    "Review",
    "SourceDocument",
    "SourceText",
    "TextBasis",
    "check_split_separation",
    "load_development",
    "load_golden_dataset",
    "load_holdout",
    "normalized_query",
    "source_text_from_cleaned_file",
    "validate_golden_dataset",
    "verify_against_cleaned_files",
    "verify_evidence",
]
