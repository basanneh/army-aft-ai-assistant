"""AFT-040: metric formulas, denominators and aggregation. Offline."""

from __future__ import annotations

from typing import Any

import pytest

from backend.evaluation.rag_metrics import (
    OUTCOMES,
    Ratio,
    aggregate_records,
    classify_outcome,
    failure_analysis,
    item_metrics,
    strict_success,
)

pytestmark = pytest.mark.unit

COUNTS = {
    "correct": 2,
    "contradicted": 0,
    "unverifiable": 0,
    "grounded": 2,
    "associations": 2,
    "associations_supporting": 2,
    "claims_with_support": 2,
    "requirements_essential": 2,
    "requirements_met": 2,
}
CITATIONS = {
    "sources_resolved": 1,
    "sources_unresolved": 0,
    "occurrences_resolved": 2,
    "occurrences_unresolved": 0,
    "malformed": 0,
}


def record(
    item: str = "q-1",
    outcome: str = "answered",
    *,
    citations: dict[str, Any] | None = None,
    answerability: str = "sufficient",
    retrieved: tuple[str, ...] = ("r1", "r2"),
    retained: tuple[str, ...] = ("r1", "r2"),
    statuses: tuple[str, str] = ("met", "met"),
    generated: bool = True,
    judged: bool = True,
    **counts: int,
) -> dict[str, Any]:
    def evidence(ids: tuple[str, ...]) -> dict[str, Any]:
        return {
            "evidence_complete": len(ids) == 2,
            "requirement_satisfaction": len(ids) / 2,
            "essential_coverage": len(ids) / 2,
            "satisfied": list(ids),
        }

    r: dict[str, Any] = {
        "item": item,
        "outcome": outcome,
        "citations": {**CITATIONS, **(citations or {})} if generated else None,
        "judge": {
            "counts": {
                **COUNTS,
                "requirements_met": statuses.count("met"),
                **counts,
            }
            if judged
            else None,
            "judgment": {
                "context_answerability": answerability,
                "requirements": [
                    {"requirement_id": i, "status": s}
                    for i, s in zip(("r1", "r2"), statuses, strict=True)
                ],
            }
            if judged
            else None,
        },
        "retrieval": evidence(retrieved),
        "retained": evidence(retained),
        "chunks": {"retrieved": 3, "included": 2, "excluded": 1},
        "usage": {
            "generator": {"input_tokens": 100, "output_tokens": 10},
            "judge": None,
        },
        "called": {"generator": True, "judge": judged},
        "latency_ms": {"retrieval": 5.0, "judge": None},
    }
    r["metrics"] = item_metrics(r)
    r["strict_success"] = strict_success(r)
    r["failure"] = failure_analysis(r)
    return r


def failed(item: str, outcome: str) -> dict[str, Any]:
    return record(item, outcome, generated=False, judged=False)


def test_ratio_zero_denominator_is_not_a_measured_zero():
    assert Ratio(0, 0).value is None
    assert Ratio(0, 3).value == 0.0
    for bad in ((2, 1), (-1, 1), (True, 1)):
        with pytest.raises(ValueError):
            Ratio(*bad)


def test_correctness_with_and_without_unverifiable_claims():
    m = record(correct=2, contradicted=1, unverifiable=3, grounded=4)["metrics"]
    assert m["correctness_verifiable"]["value"] == pytest.approx(2 / 3)
    assert m["correctness_all_claims"]["value"] == pytest.approx(2 / 6)
    assert m["unverifiable_rate"]["value"] == pytest.approx(3 / 6)
    assert m["groundedness"] == {"value": 4 / 6, "numerator": 4, "denominator": 6}


def test_grounded_without_a_supporting_citation():
    """Supported by several sources together, by none of the cited ones alone."""
    r = record(grounded=2, associations_supporting=0, claims_with_support=0)
    assert r["metrics"]["groundedness"]["value"] == 1.0
    assert r["metrics"]["citation_support"]["value"] == 0.0
    assert r["metrics"]["citation_completeness"]["value"] == 0.0
    assert r["strict_success"] is False
    assert "ungrounded_claims" not in r["failure"]["labels"]
    assert "claims_without_support" in r["failure"]["labels"]


def test_only_unverifiable_claims():
    m = record(correct=0, unverifiable=2)["metrics"]
    assert m["correctness_verifiable"]["value"] is None
    assert m["correctness_all_claims"]["value"] == 0.0


def test_citation_validity_ignores_malformed_markers():
    c = {"sources_resolved": 2, "sources_unresolved": 1, "malformed": 5}
    m = record(citations=c)["metrics"]["citation_validity"]
    assert (m["numerator"], m["denominator"]) == (2, 3)


@pytest.mark.parametrize("outcome", ["answered", "partial_answer"])
def test_strict_success(outcome: str):
    assert record(outcome=outcome)["strict_success"] is True


@pytest.mark.parametrize(
    "changes",
    [
        {"correct": 1, "contradicted": 1},
        {"correct": 1, "unverifiable": 1},
        {"grounded": 1},
        {"claims_with_support": 1},
        {"statuses": ("met", "partial")},
        {"correct": 0, "grounded": 0, "claims_with_support": 0},
        {"citations": {"sources_unresolved": 1}},
        {"citations": {"malformed": 1}},
        {"citations": {"sources_resolved": 0}},
        {"outcome": "appropriate_abstention"},
        {"outcome": "incorrect_abstention"},
    ],
)
def test_strict_failures(changes: dict[str, Any]):
    assert record(**changes)["strict_success"] is False


@pytest.mark.parametrize(
    "outcome",
    [
        "application_insufficient_evidence",
        "context_budget_exhausted",
        "incomplete_output",
        "empty_output",
        "retrieval_failure",
        "provider_failure",
        "pipeline_failure",
        "interrupted",
    ],
)
def test_technical_outcomes_are_never_strict_success(outcome: str):
    assert failed("q", outcome)["strict_success"] is False


def test_a_judge_failure_is_undetermined_unless_citations_already_fail():
    assert record(outcome="judge_failure", judged=False)["strict_success"] is None
    bad = record(outcome="judge_failure", judged=False, citations={"malformed": 1})
    assert bad["strict_success"] is False


@pytest.mark.parametrize(
    ("answer_type", "context", "retained", "outcome"),
    [
        ("answer", "insufficient", False, "answered"),
        ("partial", "partial", False, "partial_answer"),
        ("abstention", "insufficient", False, "appropriate_abstention"),
        ("abstention", "insufficient", None, "appropriate_abstention"),
        ("abstention", "insufficient", True, "incorrect_abstention"),
        ("abstention", "partial", False, "incorrect_abstention"),
        ("abstention", "sufficient", False, "incorrect_abstention"),
    ],
)
def test_outcomes(answer_type: str, context: str, retained: Any, outcome: str):
    assert (
        classify_outcome(
            answer_type=answer_type,
            context_answerability=context,
            evidence_retained=retained,
        )
        == outcome
    )


@pytest.mark.parametrize(
    ("changes", "cause"),
    [
        ({}, "generation"),
        ({"answerability": "partial"}, "generation"),  # excerpt was supplied
        ({"retrieved": (), "retained": ()}, "generation"),  # fact stated elsewhere
        ({"answerability": "partial", "retained": ("r1",)}, "context_budget_loss"),
        (
            {"answerability": "partial", "retrieved": ("r1",), "retained": ("r1",)},
            "retrieval_miss",
        ),
    ],
)
def test_unmet_requirements_are_charged_to_the_right_stage(
    changes: dict[str, Any], cause: str
):
    failure = record(statuses=("met", "missing"), **changes)["failure"]
    assert failure["unmet_requirements"] == {"r2": cause}
    assert f"unmet_requirement:{cause}" in failure["labels"]


def test_evidence_the_collection_lacks_is_not_a_retrieval_miss():
    r = record(statuses=("missing", "missing"), answerability="insufficient")
    r["retrieval"] = r["retained"] = None
    r["not_coverable"] = {"requirements": ["r2"], "retrieved": [], "retained": []}
    # r1 is in the collection, so its ordinary cause is still known.
    r["failure"] = failure_analysis(r)
    assert r["failure"]["unmet_requirements"] == {
        "r1": "retrieval_miss",
        "r2": "not_coverable",
    }
    r["not_coverable"]["retrieved"] = ["r1"]
    lost = failure_analysis(r)["unmet_requirements"]
    assert lost == {"r1": "context_budget_loss", "r2": "not_coverable"}
    r["not_coverable"]["retained"] = ["r1"]
    lost = failure_analysis(r)["unmet_requirements"]
    assert lost == {"r1": "generation", "r2": "not_coverable"}

    agg = aggregate_records([r, record("q-2")], planned=2)
    assert agg["unmet_requirements_by_cause"] == {
        "generation": 0,
        "context_budget_loss": 0,
        "retrieval_miss": 1,
        "not_coverable": 1,
    }
    assert agg["not_coverable"] == {"q-1": ["r2"]}
    assert agg["evidence"]["retrieval"]["evidence_complete"]["denominator"] == 1
    assert agg["counts"]["judged"] == 2  # the judgment itself still counts


def test_a_sufficient_context_makes_an_unmappable_requirement_a_generation_problem():
    r = record(statuses=("met", "missing"))
    r["retrieval"] = r["retained"] = None
    assert failure_analysis(r)["unmet_requirements"] == {"r2": "generation"}


def test_a_record_without_any_mapping_never_raises():
    r = record(statuses=("met", "missing"), answerability="partial")
    r["retrieval"] = r["retained"] = None
    assert failure_analysis(r)["unmet_requirements"] == {"r2": "not_coverable"}


def test_failure_labels():
    r = record(
        correct=0,
        contradicted=1,
        unverifiable=1,
        grounded=1,
        associations_supporting=1,
        claims_with_support=1,
        citations={"sources_unresolved": 1},
    )
    assert r["failure"]["labels"] == [
        "invalid_citation_references",
        "contradicted_claims",
        "unverifiable_claims",
        "ungrounded_claims",
        "unsupporting_citations",
        "claims_without_support",
    ]
    judge = record(outcome="judge_failure", judged=False)
    assert judge["failure"]["labels"] == ["judge_error"]
    assert record()["failure"]["labels"] == []


def test_aggregation_keeps_counts_exclusions_and_zeros():
    records = [
        record("q-1"),
        record("q-2", correct=0, contradicted=6, grounded=0, claims_with_support=0),
        record("q-3", outcome="judge_failure", judged=False),
        failed("q-4", "provider_failure"),
        record(
            "q-5",
            "appropriate_abstention",
            correct=0,
            grounded=0,
            associations=0,
            associations_supporting=0,
            claims_with_support=0,
            statuses=("missing", "missing"),
            answerability="insufficient",
            retained=(),
        ),
    ]
    agg = aggregate_records(records, planned=30)
    assert agg["counts"] == {
        "planned": 30,
        "attempted": 5,
        "not_attempted": 25,
        "generated": 4,
        "judged": 3,
        "abstained": 1,
        "technical_failures": 2,
    }
    assert set(agg["outcomes"]) == set(OUTCOMES)
    assert sum(o["count"] for o in agg["outcomes"].values()) == 5
    m = agg["quality_when_scored"]["correctness_all_claims"]
    assert (m["macro"], m["micro"]) == (0.5, 2 / 8)  # the measured zero stays in
    assert m["scored"] == 2
    assert m["excluded"] == {
        "judge_failure": ["q-3"],
        "not_generated:provider_failure": ["q-4"],
        "zero_denominator": ["q-5"],
    }
    assert agg["system"]["strict_success"] == {
        "successes": 1,
        "failures": 3,
        "undetermined": 1,
        "attempted": 5,
        "lower_bound": 0.2,
        "upper_bound": 0.4,
    }
    assert agg["system"]["failure_rates"]["provider_failure"]["value"] == 0.2
    assert agg["system"]["appropriate_abstentions"]["value"] == 1.0
    assert agg["completeness_funnel"] == {
        "retrieved:complete > retained:complete > answer:complete": 2,
        "retrieved:complete > retained:incomplete > answer:incomplete": 1,
    }
    assert agg["tokens"]["judge"] == {
        "calls": 3,
        "calls_with_unknown_usage": 3,
        "input_tokens": None,
        "output_tokens": None,
    }
    assert agg["latency_ms"]["retrieval"]["samples"] == 5
    assert agg["latency_ms"]["judge"] == {"samples": 0, "median": None, "p95": None}


@pytest.mark.parametrize("records", [[], [failed("q-1", "retrieval_failure")]])
def test_nothing_scored_gives_nulls_not_zeros(records: list[dict[str, Any]]):
    agg = aggregate_records(records, planned=1)
    for name, m in agg["quality_when_scored"].items():
        assert m.get("macro") is None and m.get("micro", m.get("value")) is None, name
    assert agg["system"]["strict_success"]["successes"] == 0


def test_more_records_than_questions_is_an_error():
    with pytest.raises(ValueError):
        aggregate_records([record(), record()], planned=1)
