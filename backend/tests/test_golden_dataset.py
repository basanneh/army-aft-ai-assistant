"""Golden dataset schema (AFT-015 step 1): structure, consistency, loading and
source verification. No database, model or retrieval code is involved."""

from __future__ import annotations

import copy
import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from backend.evaluation import (
    GoldenDatasetError,
    SourceText,
    load_golden_dataset,
    normalized_query,
    validate_golden_dataset,
    verify_against_cleaned_files,
    verify_evidence,
)

pytestmark = pytest.mark.unit

FIXTURE = Path(__file__).parent / "fixtures" / "golden_dataset.sample.json"
CLEANED = (
    Path(__file__).resolve().parents[2] / "data/processed/atp-7-22-02.cleaned.json"
)
CANARY = "CANARY-UNTRUSTED-7731"


def sample() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def problems(data: object) -> tuple[tuple[str, str], ...]:
    with pytest.raises(GoldenDatasetError) as raised:
        validate_golden_dataset(data)
    return raised.value.problems


def query(d: dict, i: int = 0) -> dict:
    return d["queries"][i]


def segment(d: dict, q: int = 0, r: int = 0, a: int = 0, s: int = 0) -> dict:
    return d["queries"][q]["evidence"][r]["alternatives"][a]["segments"][s]


# --- the sample ----------------------------------------------------------------


def test_sample_is_valid_and_every_record_is_a_draft():
    dataset, sha = load_golden_dataset(FIXTURE)
    assert len(sha) == 64 and len(dataset.queries) == 5
    assert {q.review.status for q in dataset.queries} == {"draft"}
    assert {q.split for q in dataset.queries} == {"development", "holdout"}
    comparison = next(q for q in dataset.queries if q.category == "comparison")
    assert len(comparison.essential) == 2 and len(comparison.evidence) == 3
    alternatives = next(q for q in dataset.queries if q.query_id == "atp-0002")
    assert len(alternatives.evidence[0].alternatives) == 2
    crossing = next(q for q in dataset.queries if q.query_id == "atp-0004")
    assert [s.page_number for s in crossing.evidence[0].alternatives[0].segments] == [
        46,
        47,
    ]


def test_a_reviewed_record_is_valid():
    d = sample()
    query(d)["review"] = {
        "status": "reviewed",
        "labeled_by": "claude",
        "reviewed_by": "reviewer-1",
        "reviewed_on": "2026-12-22",
    }
    assert validate_golden_dataset(d).queries[0].review.status == "reviewed"


# --- malformed records -----------------------------------------------------------


def _set(path: Callable[[dict], dict], key: str, value: object):
    def mutate(d: dict) -> None:
        path(d)[key] = value

    return mutate


def _delete(path: Callable[[dict], dict], key: str):
    def mutate(d: dict) -> None:
        del path(d)[key]

    return mutate


def _duplicate_query(d: dict) -> None:
    d["queries"].append(copy.deepcopy(query(d)))
    d["queries"][-1]["query"] = "A different question about the turn and lunge?"


def _same_normalized_query(d: dict) -> None:
    d["queries"].append(copy.deepcopy(query(d)))
    d["queries"][-1]["query_id"] = "atp-0099"
    d["queries"][-1]["query"] = "how do I  PERFORM the turn and lunge exercise?"


def _shift_page(d: dict) -> None:
    segment(d, 3, s=1)["page_number"] = 48


def _duplicate_alternative(d: dict) -> None:
    alternatives = query(d)["evidence"][0]["alternatives"]
    alternatives.append(copy.deepcopy(alternatives[0]))


def _duplicate_requirement_id(d: dict) -> None:
    query(d, 2)["evidence"][1]["requirement_id"] = "r1"


def _duplicate_source(d: dict) -> None:
    d["sources"].append(copy.deepcopy(d["sources"][0]))


def _no_essential(d: dict) -> None:
    query(d)["evidence"][0]["relevance"] = "supporting"


def _length_mismatch(d: dict) -> None:
    segment(d)["start"] += 1


def _end_before_start(d: dict) -> None:
    segment(d)["end"] = segment(d)["start"]


def _review(**fields):
    def mutate(d: dict) -> None:
        query(d)["review"].update(fields)

    return mutate


_Q = query
_SEG = segment
_SRC = lambda d: d["sources"][0]  # noqa: E731
_REQ = lambda d: query(d)["evidence"][0]  # noqa: E731
_TOP = lambda d: d  # noqa: E731

MALFORMED = {
    # structure
    "missing field": (_delete(_Q, "split"), "split", "Field required"),
    "similarity score field": (
        _set(_REQ, "similarity", 0.82),
        "similarity",
        "Extra inputs",
    ),
    "chunk id ground truth": (
        _set(_Q, "chunk_ids", ["x:y@0-1"]),
        "chunk_ids",
        "Extra inputs",
    ),
    "schema version": (_set(_TOP, "schema_version", "1"), "schema_version", "Input"),
    "no queries": (_set(_TOP, "queries", []), "queries", "at least 1"),
    "query id pattern": (_set(_Q, "query_id", "ATP 1"), "query_id", "pattern"),
    "page as string": (_set(_SEG, "page_number", "73"), "page_number", "integer"),
    "offset as bool": (_set(_SEG, "start", True), "start", "integer"),
    "unknown category": (_set(_Q, "category", "general"), "category", "Input"),
    "unknown difficulty": (_set(_Q, "difficulty", "trivial"), "difficulty", "Input"),
    "unknown split": (_set(_Q, "split", "test"), "split", "Input"),
    "unknown relevance": (_set(_REQ, "relevance", "high"), "relevance", "Input"),
    "blank query": (_set(_Q, "query", "   "), "query", "blank"),
    "control character in query": (
        _set(_Q, "query", "turn\nand lunge"),
        "query",
        "control characters",
    ),
    "impossible review date": (
        _review(status="reviewed", reviewed_by="reviewer-1", reviewed_on="2026-02-30"),
        "reviewed_on",
        "calendar date",
    ),
    "uppercase sha256": (
        _set(_SRC, "source_pdf_sha256", "A" * 64),
        "source_pdf_sha256",
        "pattern",
    ),
    # consistency
    "duplicate query id": (_duplicate_query, "query_id", "duplicate query id"),
    "same normalized query": (
        _same_normalized_query,
        "queries[5] (atp-0099).query",
        "same normalized text as query atp-0001",
    ),
    "no essential requirement": (_no_essential, "evidence", "essential"),
    "length differs from offsets": (_length_mismatch, "text", "end - start"),
    "end not after start": (_end_before_start, "end", "greater than start"),
    "page beyond the document": (
        _set(_SEG, "page_number", 999),
        "page_number",
        "beyond the source's 264 pages",
    ),
    "unknown edition": (
        lambda d: query(d)["evidence"][0]["alternatives"][0].update(
            edition_id="atp-7-22-02@1999-01-01"
        ),
        "edition_id",
        "not one of the dataset's sources",
    ),
    "non-consecutive pages": (_shift_page, "segments[1].page_number", "consecutive"),
    "duplicate alternative": (_duplicate_alternative, "alternatives[1]", "duplicate"),
    "duplicate requirement id": (_duplicate_requirement_id, "requirement_id", "dup"),
    "duplicate source": (_duplicate_source, "sources[1].edition_id", "duplicate"),
    "edition without document prefix": (
        _set(_SRC, "edition_id", "other@2020-10-01"),
        "sources[0].edition_id",
        "document id",
    ),
    "draft with a reviewer": (_review(reviewed_by="reviewer-1"), "review", "draft"),
    "reviewed without a date": (
        _review(status="reviewed", reviewed_by="reviewer-1"),
        "review",
        "reviewed_on",
    ),
    "reviewer is the labeler": (
        _review(status="reviewed", reviewed_by="claude", reviewed_on="2026-12-22"),
        "reviewed_by",
        "must not be the labeler",
    ),
}


@pytest.mark.parametrize("case", MALFORMED, ids=list(MALFORMED))
def test_malformed_records_are_rejected(case):
    mutate, location, message = MALFORMED[case]
    d = sample()
    mutate(d)
    found = problems(d)
    assert any(location in loc and message in msg for loc, msg in found), found


def test_a_non_object_is_rejected():
    assert problems([sample()])[0][1].startswith("expected a JSON object")


def test_a_lone_surrogate_is_rejected():
    d = sample()
    query(d)["query"] = "turn and lunge \ud800"
    assert any("surrogate" in msg for _, msg in problems(d))


def test_duplicate_json_keys_and_oversize_files_are_rejected(tmp_path):
    text = FIXTURE.read_text(encoding="utf-8")
    duplicated = tmp_path / "dup.json"
    duplicated.write_text(
        text.replace('"split": "holdout"', '"split": "holdout", "split": "development"')
    )
    with pytest.raises(GoldenDatasetError, match="duplicate JSON key 'split'"):
        load_golden_dataset(duplicated)
    with pytest.raises(GoldenDatasetError, match="limit"):
        load_golden_dataset(FIXTURE, limit=1024)


def test_untrusted_text_never_appears_in_errors():
    d = sample()
    query(d)["query"] = f"{CANARY}\nmore"
    segment(d, 1)["text"] = f"{CANARY} {segment(d, 1)['text']}"
    error = pytest.raises(GoldenDatasetError, validate_golden_dataset, d).value
    assert CANARY not in str(error) and error.total >= 1


def test_validation_is_deterministic():
    d = sample()
    _duplicate_query(d)
    _no_essential(d)
    _length_mismatch(d)
    first, second = problems(d), problems(copy.deepcopy(d))
    assert first == second and len(first) >= 3


def test_query_normalization_ignores_case_and_whitespace_only():
    assert normalized_query("  How  DO I\tlunge? ") == "how do i lunge?"
    assert normalized_query("How do I lunge?") != normalized_query("How to lunge?")


# --- source verification (in memory) -------------------------------------------

PAGE_1 = "# 1. ROWER\n\nThe rower starts supine. It prepares"
PAGE_2 = " the Soldier for sitting.\n\nRepeat 5 times."
SHA = "a" * 64
PDF = "b" * 64
EDITION = "drill-doc@2020-01-01"


def synthetic() -> tuple[dict, SourceText]:
    start = PAGE_1.index("It prepares")
    end = PAGE_2.index("sitting.") + len("sitting.")
    data = {
        "schema_version": "aft-015-golden/1",
        "dataset_id": "synthetic",
        "description": "Synthetic verification data.",
        "sources": [
            {
                "document_id": "drill-doc",
                "edition_id": EDITION,
                "publication_number": "TEST 1",
                "source_pdf_sha256": PDF,
                "total_pages": 2,
                "text_basis": {
                    "checkpoint": "cleaned",
                    "schema_version": "2.2",
                    "cleaning_rules_version": "1",
                    "sha256": SHA,
                },
            }
        ],
        "queries": [
            {
                "query_id": "s-1",
                "query": "What does the rower prepare the Soldier for?",
                "category": "instructional-detail",
                "difficulty": "medium",
                "split": "development",
                "evidence": [
                    {
                        "requirement_id": "r1",
                        "label": "purpose",
                        "relevance": "essential",
                        "alternatives": [
                            {
                                "edition_id": EDITION,
                                "segments": [
                                    {
                                        "page_number": 1,
                                        "printed_page": "1-1",
                                        "start": start,
                                        "end": len(PAGE_1),
                                        "text": PAGE_1[start:],
                                    },
                                    {
                                        "page_number": 2,
                                        "printed_page": None,
                                        "start": 0,
                                        "end": end,
                                        "text": PAGE_2[:end],
                                    },
                                ],
                            }
                        ],
                    }
                ],
                "review": {
                    "status": "draft",
                    "labeled_by": "claude",
                    "reviewed_by": None,
                    "reviewed_on": None,
                },
            }
        ],
    }
    text = SourceText(
        sha256=SHA,
        schema_version="2.2",
        cleaning_rules_version="1",
        document_id="drill-doc",
        edition_id=EDITION,
        total_pages=2,
        pdf_sha256=PDF,
        pages={1: (PAGE_1, "1-1"), 2: (PAGE_2, "1-2")},
    )
    return data, text


def verification_problems(data: dict, *texts: SourceText) -> tuple:
    dataset = validate_golden_dataset(data)
    with pytest.raises(GoldenDatasetError) as raised:
        verify_evidence(dataset, texts)
    return raised.value.problems


def test_matching_evidence_across_a_page_break_verifies():
    data, text = synthetic()
    verify_evidence(validate_golden_dataset(data), [text])


def test_text_must_match_exactly_at_the_offsets():
    data, text = synthetic()
    seg = segment(data, s=1)
    seg["text"] = PAGE_2[1 : seg["end"] + 1]  # same length, shifted by one
    seg["start"], seg["end"] = 0, len(seg["text"])
    found = verification_problems(data, text)
    assert any("segments[1].text" in loc for loc, _ in found), found


def test_printed_label_must_match():
    data, text = synthetic()
    segment(data)["printed_page"] = "1-9"
    found = verification_problems(data, text)
    assert any("printed_page" in loc and "'1-1'" in msg for loc, msg in found)


@pytest.mark.parametrize(
    ("field", "value", "location"),
    [
        ("sha256", "c" * 64, "text_basis.sha256"),
        ("schema_version", "2.3", "text_basis.schema_version"),
        ("cleaning_rules_version", "2", "text_basis.cleaning_rules_version"),
        ("document_id", "other-doc", "document_id"),
        ("total_pages", 3, "total_pages"),
        ("pdf_sha256", None, "source_pdf_sha256"),
    ],
)
def test_checkpoint_identity_and_versions_must_match(field, value, location):
    data, text = synthetic()
    found = verification_problems(data, dataclasses.replace(text, **{field: value}))
    assert [loc for loc, _ in found] == [f"sources[0].{location}"]


def test_each_edition_needs_its_own_checkpoint():
    data, text = synthetic()
    other = dataclasses.replace(text, edition_id="drill-doc@2021-01-01")
    found = verification_problems(data, other)
    assert ("checkpoints", f"no cleaned checkpoint supplied for {EDITION}") in found
    assert any("not one of the dataset's sources" in msg for _, msg in found)
    duplicate = verification_problems(data, text, text)
    assert any("second checkpoint" in msg for _, msg in duplicate)


def test_page_continuation_rules():
    data, text = synthetic()
    first = segment(data)
    first["end"] -= 1
    first["text"] = first["text"][:-1]
    found = verification_problems(data, text)
    assert any("segments[0].end" in loc and "end the page" in msg for loc, msg in found)

    data, _ = synthetic()
    second = segment(data, s=1)
    second["start"] += 1
    second["text"] = second["text"][1:]
    found = verification_problems(data, text)
    assert any("segments[1].start" in loc for loc, _ in found)


def test_verification_errors_do_not_contain_document_text():
    data, text = synthetic()
    original = segment(data)["text"]
    marker = "QZX7"  # same length as the original, so only verification fails
    segment(data)["text"] = marker + original[len(marker) :]
    found = verification_problems(data, text)
    assert found and all(marker not in loc + msg for loc, msg in found)


# --- the real cleaned checkpoint ---------------------------------------------------


def test_sample_verifies_against_the_real_cleaned_checkpoint():
    """Missing checkpoint: skipped (gitignored data). A different checkpoint
    (hash, versions or text): the verification fails, never skips."""
    if not CLEANED.is_file():
        pytest.skip(f"{CLEANED.name} is missing: source verification NOT run")
    dataset, _ = load_golden_dataset(FIXTURE)
    verify_against_cleaned_files(dataset, [CLEANED])
