"""Development and holdout golden datasets (AFT-015, step 2).

The two splits are separate files so that routine work loads only the
development set:

- ``load_development()``: for routine retrieval evaluation and tuning.
- ``load_holdout()``: **final evaluation only**. Never use holdout questions
  for retrieval tuning or configuration selection.

``check_split_separation`` checks that the two files are separate. Evidence
interval non-overlap is a deterministic proxy for "not answered by the same
text"; it does **not** guarantee semantic independence (a paraphrase answered
elsewhere in the publication passes), which manual review must ensure.

Version policy: v1 is a draft that may be corrected until it is manually
reviewed and approved. After approval it is frozen; any change to a question
or its evidence requires a new version (new files and ``dataset_id``).
"""

from __future__ import annotations

from pathlib import Path

from backend.evaluation.golden import (
    EvidenceSpan,
    GoldenDataset,
    GoldenDatasetError,
    load_golden_dataset,
    normalized_query,
)
from backend.ingestion.schema import Problem

DATASETS = Path(__file__).with_name("datasets")
DEVELOPMENT_PATH = DATASETS / "atp-7-22-02.golden.dev.v1.json"
HOLDOUT_PATH = DATASETS / "holdout" / "atp-7-22-02.golden.holdout.v1.json"


def _require_split(dataset: GoldenDataset, split: str) -> GoldenDataset:
    problems = [
        (f"queries[{i}] ({q.query_id}).split", f"expected {split!r}")
        for i, q in enumerate(dataset.queries)
        if q.split != split
    ]
    if problems:
        raise GoldenDatasetError(problems, heading=f"Not a {split} dataset")
    return dataset


def load_development(
    path: str | Path = DEVELOPMENT_PATH,
) -> tuple[GoldenDataset, str]:
    """The development golden dataset and its file SHA-256.

    Raises:
        OSError: The file cannot be read.
        GoldenDatasetError: Invalid, or a record is not ``development``.
    """
    dataset, sha256 = load_golden_dataset(path)
    return _require_split(dataset, "development"), sha256


def load_holdout(path: str | Path = HOLDOUT_PATH) -> tuple[GoldenDataset, str]:
    """The holdout golden dataset, for final evaluation only.

    Raises:
        OSError: The file cannot be read.
        GoldenDatasetError: Invalid, or a record is not ``holdout``.
    """
    dataset, sha256 = load_golden_dataset(path)
    return _require_split(dataset, "holdout"), sha256


def _intervals(dataset: GoldenDataset) -> list[tuple[str, str, int, int, int]]:
    """(query id, edition, page, start, end) for every evidence segment."""
    spans: list[tuple[str, EvidenceSpan]] = [
        (q.query_id, span)
        for q in dataset.queries
        for r in q.evidence
        for span in r.alternatives
    ]
    return [
        (query_id, span.edition_id, s.page_number, s.start, s.end)
        for query_id, span in spans
        for s in span.segments
    ]


def check_split_separation(development: GoldenDataset, holdout: GoldenDataset) -> None:
    """Check that the development and holdout datasets are separate.

    Each file holds only its own split; both declare identical sources; query
    ids and normalized query texts are disjoint; and no holdout evidence
    interval overlaps any development evidence interval (all relevance
    levels, same edition and page).

    Non-overlap does not guarantee semantic independence.

    Raises:
        GoldenDatasetError: Every problem found, in a deterministic order.
    """
    problems: list[Problem] = []
    for name, dataset, split in (
        ("development", development, "development"),
        ("holdout", holdout, "holdout"),
    ):
        problems += [
            (f"{name}.queries[{i}] ({q.query_id}).split", f"expected {split!r}")
            for i, q in enumerate(dataset.queries)
            if q.split != split
        ]
    if [s.model_dump() for s in development.sources] != [
        s.model_dump() for s in holdout.sources
    ]:
        problems.append(
            ("sources", "development and holdout declare different sources")
        )

    dev_ids = {q.query_id for q in development.queries}
    dev_texts = {normalized_query(q.query): q.query_id for q in development.queries}
    for i, q in enumerate(holdout.queries):
        where = f"holdout.queries[{i}] ({q.query_id})"
        if q.query_id in dev_ids:
            problems.append((f"{where}.query_id", "also a development query id"))
        if normalized_query(q.query) in dev_texts:
            problems.append(
                (
                    f"{where}.query",
                    "same normalized text as development query "
                    f"{dev_texts[normalized_query(q.query)]}",
                )
            )

    dev_intervals = _intervals(development)
    for query_id, edition, page, start, end in _intervals(holdout):
        overlaps = sorted(
            {
                dev_id
                for dev_id, dev_edition, dev_page, dev_start, dev_end in dev_intervals
                if (dev_edition, dev_page) == (edition, page)
                and max(start, dev_start) < min(end, dev_end)
            }
        )
        if overlaps:
            problems.append(
                (
                    f"holdout {query_id}",
                    f"evidence on page {page} [{start}:{end}] overlaps development "
                    f"evidence of {', '.join(overlaps)}",
                )
            )
    if problems:
        raise GoldenDatasetError(
            problems, heading="Development and holdout are not separated"
        )
