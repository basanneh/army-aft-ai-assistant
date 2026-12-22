"""The v1 golden datasets (AFT-015 step 2): distribution, review-state
consistency, split separation, source verification and checklist/README
hashes. No retrieval is run."""

from __future__ import annotations

import copy
import hashlib
import re
from collections import Counter
from pathlib import Path

import pytest

from backend.evaluation import (
    DEVELOPMENT_PATH,
    HOLDOUT_PATH,
    GoldenDataset,
    GoldenDatasetError,
    check_split_separation,
    load_development,
    load_holdout,
    validate_golden_dataset,
    verify_against_cleaned_files,
)

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
CLEANED = REPO / "data/processed/atp-7-22-02.cleaned.json"
README = REPO / "README.md"


@pytest.fixture(scope="module")
def development() -> GoldenDataset:
    return load_development()[0]


@pytest.fixture(scope="module")
def holdout() -> GoldenDataset:
    return load_holdout()[0]


def _essential(query) -> int:
    return sum(r.relevance == "essential" for r in query.evidence)


# --- distribution (the approved v1 targets) ------------------------------------


def test_v1_distribution_matches_the_approved_targets(development, holdout):
    queries = [*development.queries, *holdout.queries]
    assert (len(development.queries), len(holdout.queries)) == (30, 10)
    assert Counter(q.difficulty for q in queries) == {
        "easy": 12,
        "medium": 18,
        "hard": 10,
    }
    assert Counter(q.category for q in queries) == {
        "direct-exercise": 10,
        "modified-exercise": 6,
        "exercise-order": 5,
        "drill-group": 5,
        "instructional-detail": 6,
        "terminology": 4,
        "comparison": 4,
    }
    assert sum(_essential(q) > 1 for q in queries) >= 10


def test_v1_covers_alternatives_and_page_crossing_evidence(development):
    spans = [
        span for q in development.queries for r in q.evidence for span in r.alternatives
    ]
    assert any(len(r.alternatives) > 1 for q in development.queries for r in q.evidence)
    assert any(len(span.segments) > 1 for span in spans)


# --- review state ------------------------------------------------------------------


def test_review_state_is_consistent(development, holdout):
    """Drafts have no reviewer; reviewed records have an independent reviewer
    and a date (the schema enforces this too). Records may move from draft to
    reviewed; this test does not require either state."""
    for query in [*development.queries, *holdout.queries]:
        review = query.review
        if review.status == "draft":
            assert review.reviewed_by is None and review.reviewed_on is None
        else:
            assert review.reviewed_by not in (None, review.labeled_by)
            assert review.reviewed_on is not None


# --- split separation -----------------------------------------------------------------


def test_development_and_holdout_are_separated(development, holdout):
    check_split_separation(development, holdout)


def _dump(dataset: GoldenDataset) -> dict:
    return copy.deepcopy(dataset.model_dump(mode="json"))


def _separation_problems(dev: dict, hold: dict) -> tuple:
    with pytest.raises(GoldenDatasetError) as raised:
        check_split_separation(
            validate_golden_dataset(dev), validate_golden_dataset(hold)
        )
    return raised.value.problems


def test_separation_rejects_wrong_splits_shared_ids_and_texts(development, holdout):
    dev, hold = _dump(development), _dump(holdout)
    hold["queries"][0]["query_id"] = dev["queries"][0]["query_id"]
    hold["queries"][1]["query"] = dev["queries"][1]["query"].upper()
    hold["queries"][2]["split"] = "development"
    found = _separation_problems(dev, hold)
    messages = " | ".join(f"{loc}: {msg}" for loc, msg in found)
    assert "also a development query id" in messages
    assert "same normalized text as development query atp-d002" in messages
    assert "expected 'holdout'" in messages


def test_separation_rejects_overlapping_evidence(development, holdout):
    dev, hold = _dump(development), _dump(holdout)
    copied = copy.deepcopy(dev["queries"][0]["evidence"][0])
    hold["queries"][0]["evidence"].append({**copied, "requirement_id": "r9"})
    found = _separation_problems(dev, hold)
    assert any("overlaps development evidence of atp-d001" in msg for _, msg in found)


def test_separation_rejects_different_sources(development, holdout):
    dev, hold = _dump(development), _dump(holdout)
    hold["sources"][0]["publication_number"] = "ATP 7-22.03"
    found = _separation_problems(dev, hold)
    assert ("sources", "development and holdout declare different sources") in found


def test_each_loader_refuses_the_other_split():
    with pytest.raises(GoldenDatasetError, match="Not a development dataset"):
        load_development(HOLDOUT_PATH)
    with pytest.raises(GoldenDatasetError, match="Not a holdout dataset"):
        load_holdout(DEVELOPMENT_PATH)


# --- source verification ----------------------------------------------------------------


def test_v1_evidence_verifies_against_the_real_cleaned_checkpoint(development, holdout):
    """Missing checkpoint: skipped (gitignored data). A different checkpoint:
    the verification fails, never skips."""
    if not CLEANED.is_file():
        pytest.skip(f"{CLEANED.name} is missing: source verification NOT run")
    verify_against_cleaned_files(development, [CLEANED])
    verify_against_cleaned_files(holdout, [CLEANED])


# --- recorded hashes ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path", [DEVELOPMENT_PATH, HOLDOUT_PATH], ids=["dev", "holdout"]
)
def test_checklist_and_readme_record_the_current_dataset_hash(path):
    """A changed dataset without updated hashes fails here."""
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    checklist = path.with_name(path.name.removesuffix(".json") + ".review.md")
    header = checklist.read_text(encoding="utf-8").split("## How to review")[0]
    assert re.search(rf"Dataset SHA-256: `{sha}`", header), checklist.name
    assert sha in README.read_text(encoding="utf-8"), "README dataset hash"
