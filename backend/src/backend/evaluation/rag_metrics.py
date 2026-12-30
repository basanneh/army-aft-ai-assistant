"""End-to-end RAG metrics (AFT-040): pure functions over recorded counts.

No model, database or provider. Every metric is a :class:`Ratio` of counts, so
its numerator and denominator are always reported and a zero denominator is
``None`` (not measurable), never a measured zero.

Units
-----
- *claim*: one factual statement the judge found in the answer.
- *association*: one (claim, citation occurrence) pair the judge listed, plus
  every citation occurrence it could attach to no claim (never supporting).
- *citation validity* counts unique source IDs instead; malformed markers are
  not in it and are reported on their own.

Aggregation
-----------
Per-question values are calculated first. ``macro`` is the mean of the
per-question values (each question weighs the same); ``micro`` is the sum of
numerators over the sum of denominators (each claim, requirement or citation
weighs the same). Questions without a value are listed with the reason;
measured zeros always stay in.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from backend.retrieval.__main__ import summarize

METRICS_VERSION = "1.3.0"
"""Part of every run's identity: change it whenever a formula, the answer
segmentation or the validation of judgments changes.

1.1.0: groundedness is defined over the combined context, and a requirement
needs a correct claim for ``partial`` as well as for ``met``.

1.2.0: a stated gap beside facts no longer forces ``partial``. It may also be a
remark in an ``answer`` or, if no requirement is credited, an ``abstention``.

1.3.0: the cause ``not_coverable`` for unmet requirements whose evidence the
collection does not hold in full, and database failures no longer finish a
question. Results of runs without either are unchanged."""

UNMET_CAUSES: Mapping[str, str] = {
    "generation": "the evidence was supplied",
    "context_budget_loss": "the evidence was retrieved, then left out",
    "retrieval_miss": "the collection holds the evidence, retrieval missed it",
    "not_coverable": "the collection does not hold the evidence in full, so "
    "retrieval cannot be blamed",
}

OUTCOMES: Mapping[str, str] = {
    "answered": "generated, judged as an answer",
    "partial_answer": "generated, judged as answering part and stating the gap",
    "appropriate_abstention": "the model abstained and the supplied context "
    "did not contain the answer",
    "incorrect_abstention": "the model abstained although the supplied context "
    "contained at least part of the answer",
    "application_insufficient_evidence": "retrieval returned nothing; no call",
    "context_budget_exhausted": "evidence was retrieved but none fit; no call",
    "incomplete_output": "generation stopped early",
    "empty_output": "generation finished with no text",
    "retrieval_failure": "the question could not be encoded or searched",
    "provider_failure": "the generator call failed",
    "pipeline_failure": "context, prompt or citation processing error",
    "judge_failure": "an answer exists but has no valid judgment",
    "interrupted": "a generator call started and its result is unknown",
}
GENERATED = frozenset(
    {
        "answered",
        "partial_answer",
        "appropriate_abstention",
        "incorrect_abstention",
        "judge_failure",
    }
)
JUDGED = GENERATED - {"judge_failure"}
TECHNICAL_FAILURES = (
    "context_budget_exhausted",
    "incomplete_output",
    "empty_output",
    "retrieval_failure",
    "provider_failure",
    "pipeline_failure",
    "judge_failure",
    "interrupted",
)


@dataclass(frozen=True, slots=True)
class Ratio:
    numerator: int
    denominator: int

    def __post_init__(self) -> None:
        if not (
            type(self.numerator) is int
            and type(self.denominator) is int
            and 0 <= self.numerator <= self.denominator
        ):
            raise ValueError("a ratio needs integers with 0 <= numerator <= total")

    @property
    def value(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "numerator": self.numerator,
            "denominator": self.denominator,
        }


# name -> (numerator count, denominator counts, needs a judgment, description)
FORMULAS: Mapping[str, tuple[str, tuple[str, ...], bool, str]] = {
    "correctness_verifiable": (
        "correct",
        ("correct", "contradicted"),
        True,
        "correct / (correct + contradicted) claims",
    ),
    "correctness_all_claims": (
        "correct",
        ("correct", "contradicted", "unverifiable"),
        True,
        "correct / (correct + contradicted + unverifiable) claims",
    ),
    "unverifiable_rate": (
        "unverifiable",
        ("correct", "contradicted", "unverifiable"),
        True,
        "unverifiable / all claims",
    ),
    "groundedness": (
        "grounded",
        ("correct", "contradicted", "unverifiable"),
        True,
        "claims supported by the combined supplied context / all claims",
    ),
    "requirement_completeness": (
        "requirements_met",
        ("requirements_essential",),
        True,
        "met / essential requirements (partial is not met)",
    ),
    "citation_support": (
        "associations_supporting",
        ("associations",),
        True,
        "supporting / all claim-citation associations",
    ),
    "citation_completeness": (
        "claims_with_support",
        ("correct", "contradicted", "unverifiable"),
        True,
        "claims with at least one supporting citation / all claims",
    ),
    "citation_validity": (
        "sources_resolved",
        ("sources_resolved", "sources_unresolved"),
        False,
        "unique resolved / unique well-formed source IDs (malformed excluded)",
    ),
}


def ratio(name: str, counts: Mapping[str, int]) -> Ratio:
    numerator, denominator, _, _ = FORMULAS[name]
    return Ratio(counts[numerator], sum(counts[d] for d in denominator))


def item_metrics(record: Mapping[str, Any]) -> dict[str, dict[str, Any] | None]:
    """Every metric of one record; ``None`` when its counts do not exist."""
    out: dict[str, dict[str, Any] | None] = {}
    for name, (_, _, judged, _) in FORMULAS.items():
        counts = record["judge"]["counts"] if judged else record["citations"]
        out[name] = None if counts is None else ratio(name, counts).as_dict()
    return out


def classify_outcome(
    *,
    answer_type: str,
    context_answerability: str,
    evidence_retained: bool | None,
) -> str:
    """The outcome of a judged answer.

    When every essential excerpt was in the supplied context, that decides the
    answerability: an abstention is then incorrect whatever the judge thought.
    """
    if answer_type != "abstention":
        return "partial_answer" if answer_type == "partial" else "answered"
    insufficient = context_answerability == "insufficient" and not evidence_retained
    return "appropriate_abstention" if insufficient else "incorrect_abstention"


def strict_success(record: Mapping[str, Any]) -> bool | None:
    """Strict end-to-end success for a question the publication answers.

    ``None`` only when a judge failure leaves it undetermined and no
    deterministic check already rules success out.
    """
    if record["outcome"] not in GENERATED:
        return False
    c = record["citations"]
    if c["sources_unresolved"] or c["malformed"] or not c["sources_resolved"]:
        return False
    if record["outcome"] == "judge_failure":
        return None
    j = record["judge"]["counts"]
    claims = j["correct"] + j["contradicted"] + j["unverifiable"]
    return (
        record["outcome"] in ("answered", "partial_answer")
        and claims > 0
        and j["correct"] == claims
        and j["grounded"] == claims
        and j["claims_with_support"] == claims
        and j["requirements_met"] == j["requirements_essential"]
    )


def failure_analysis(record: Mapping[str, Any]) -> dict[str, Any]:
    """What went wrong, and where each unmet requirement was lost.

    An unmet requirement is a *generation* problem when the evidence was
    supplied: its excerpt was fully in the context, or the judge found the
    context sufficient (the same fact can be stated elsewhere). Only otherwise
    is it a context budget loss (retrieved, then excluded) or a retrieval miss.
    Evidence that the collection cannot cover is ``not_coverable`` instead; the
    question's other requirements keep their ordinary causes.
    """
    outcome = record["outcome"]
    labels: list[str] = []
    if outcome in ("retrieval_failure", "provider_failure", "pipeline_failure"):
        labels.append(outcome)
    elif outcome == "judge_failure":
        labels.append("judge_error")
    elif outcome in TECHNICAL_FAILURES or outcome in (
        "incorrect_abstention",
        "appropriate_abstention",
        "application_insufficient_evidence",
    ):
        labels.append(outcome)

    citations = record["citations"]
    if citations and (citations["sources_unresolved"] or citations["malformed"]):
        labels.append("invalid_citation_references")

    unmet: dict[str, str] = {}
    counts = record["judge"]["counts"]
    if counts is not None:
        claims = counts["correct"] + counts["contradicted"] + counts["unverifiable"]
        for label, present in (
            ("contradicted_claims", counts["contradicted"]),
            ("unverifiable_claims", counts["unverifiable"]),
            ("ungrounded_claims", claims - counts["grounded"]),
            (
                "unsupporting_citations",
                counts["associations"] - counts["associations_supporting"],
            ),
            ("claims_without_support", claims - counts["claims_with_support"]),
        ):
            if present:
                labels.append(label)
        judgment = record["judge"]["judgment"]
        sufficient = judgment["context_answerability"] == "sufficient"
        uncovered, retrieved, retained = _evidence_found(record)
        for r in judgment["requirements"]:
            if r["status"] == "met":
                continue
            rid = r["requirement_id"]
            if sufficient or rid in retained:
                unmet[rid] = "generation"
            elif uncovered is None or rid in uncovered:
                unmet[rid] = "not_coverable"
            elif rid in retrieved:
                unmet[rid] = "context_budget_loss"
            else:
                unmet[rid] = "retrieval_miss"
        labels += [f"unmet_requirement:{c}" for c in sorted(set(unmet.values()))]
    return {"labels": labels, "unmet_requirements": unmet}


def _evidence_found(
    record: Mapping[str, Any],
) -> tuple[Sequence[str] | None, Sequence[str], Sequence[str]]:
    """Requirement ids: not coverable, satisfied when retrieved, satisfied when
    supplied. The first is ``None`` when the record has no mapping at all."""
    partial = record.get("not_coverable")
    if partial is not None:
        return partial["requirements"], partial["retrieved"], partial["retained"]
    if record["retrieval"] is None or record["retained"] is None:
        return None, (), ()
    return (), record["retrieval"]["satisfied"], record["retained"]["satisfied"]


# --- aggregation ---------------------------------------------------------------


def _unavailable(record: Mapping[str, Any], name: str) -> str:
    """Why a record has no value for a metric."""
    needs_judge = FORMULAS[name][2]
    if record["metrics"][name] is None:
        if record["outcome"] in GENERATED and needs_judge:
            return "judge_failure"
        return f"not_generated:{record['outcome']}"
    return "zero_denominator"


def aggregate_metric(records: Sequence[Mapping[str, Any]], name: str) -> dict[str, Any]:
    scored = []
    excluded: dict[str, list[str]] = {}
    for r in records:
        m = r["metrics"][name]
        if m is None or m["value"] is None:
            excluded.setdefault(_unavailable(r, name), []).append(r["item"])
        else:
            scored.append(m)
    total = Ratio(
        sum(m["numerator"] for m in scored), sum(m["denominator"] for m in scored)
    )
    return {
        "formula": FORMULAS[name][3],
        "macro": statistics.fmean(m["value"] for m in scored) if scored else None,
        "micro": total.value,
        "numerator": total.numerator,
        "denominator": total.denominator,
        "scored": len(scored),
        "excluded": excluded,
    }


def _rate(numerator: int, denominator: int) -> dict[str, Any]:
    return Ratio(numerator, denominator).as_dict()


def _latency(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    stages = ("retrieval", "assembly", "prompt", "generation", "citation")
    for stage in (*stages, "application", "judge"):
        samples = [
            r["latency_ms"][stage]
            for r in records
            if r["latency_ms"].get(stage) is not None
        ]
        out[stage] = {
            "samples": len(samples),
            **(summarize(samples) if samples else {"median": None, "p95": None}),
        }
    return out


def _tokens(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Token sums of the calls that reported usage; unknown is counted, not 0."""
    out = {}
    for role in ("generator", "judge"):
        called = [r["usage"][role] for r in records if r["called"][role]]
        known = [u for u in called if u is not None]
        out[role] = {
            "calls": len(called),
            "calls_with_unknown_usage": len(called) - len(known),
            "input_tokens": sum(u["input_tokens"] for u in known) if known else None,
            "output_tokens": sum(u["output_tokens"] for u in known) if known else None,
        }
    return out


def aggregate_records(
    records: Sequence[Mapping[str, Any]], *, planned: int
) -> dict[str, Any]:
    """The report's aggregate section.

    ``planned`` is the size of the dataset; ``records`` are the attempted
    questions, each with a final outcome. The two kinds of quality number stay
    apart: ``quality_when_scored`` is conditional on a usable judgment;
    ``system`` is measured over every attempted question.
    """
    n = len(records)
    if n > planned:
        raise ValueError("more records than planned questions")
    outcome = {o: [r["item"] for r in records if r["outcome"] == o] for o in OUTCOMES}
    generated = sum(len(outcome[o]) for o in GENERATED)
    judged = [r for r in records if r["outcome"] in JUDGED]
    verdicts = [r["strict_success"] for r in records]
    wins, unknown = verdicts.count(True), verdicts.count(None)
    abstained = len(outcome["appropriate_abstention"]) + len(
        outcome["incorrect_abstention"]
    )

    def complete(r: Mapping[str, Any]) -> bool:
        c = r["judge"]["counts"]
        return c["requirements_met"] == c["requirements_essential"]

    funnel: dict[str, int] = {}
    for r in judged:
        if r["retrieval"] is None or r["retained"] is None:
            continue  # evidence not coverable in the collection
        key = " > ".join(
            f"{stage}:{'complete' if ok else 'incomplete'}"
            for stage, ok in (
                ("retrieved", r["retrieval"]["evidence_complete"]),
                ("retained", r["retained"]["evidence_complete"]),
                ("answer", complete(r)),
            )
        )
        funnel[key] = funnel.get(key, 0) + 1

    evidence = {}
    for stage in ("retrieval", "retained"):
        have = [r[stage] for r in records if r[stage] is not None]
        evidence[stage] = {
            "evidence_complete": _rate(
                sum(e["evidence_complete"] for e in have), len(have)
            ),
            "requirement_satisfaction_macro": statistics.fmean(
                e["requirement_satisfaction"] for e in have
            )
            if have
            else None,
            "essential_coverage_macro": statistics.fmean(
                e["essential_coverage"] for e in have
            )
            if have
            else None,
        }

    labels: dict[str, list[str]] = {}
    lost = dict.fromkeys(UNMET_CAUSES, 0)
    for r in records:
        for label in r["failure"]["labels"]:
            labels.setdefault(label, []).append(r["item"])
        for cause in r["failure"]["unmet_requirements"].values():
            lost[cause] += 1

    chunks = [r["chunks"] for r in records if r["chunks"] is not None]
    cited = [r["citations"] for r in records if r["citations"] is not None]
    return {
        "counts": {
            "planned": planned,
            "attempted": n,
            "not_attempted": planned - n,
            "generated": generated,
            "judged": len(judged),
            "abstained": abstained,
            "technical_failures": sum(len(outcome[o]) for o in TECHNICAL_FAILURES),
        },
        "outcomes": {o: {"count": len(i), "items": i} for o, i in outcome.items()},
        "quality_when_scored": {
            **{name: aggregate_metric(records, name) for name in FORMULAS},
            "complete_answers": _rate(sum(map(complete, judged)), len(judged)),
        },
        "system": {
            "strict_success": {
                "successes": wins,
                "failures": verdicts.count(False),
                "undetermined": unknown,
                "attempted": n,
                "lower_bound": Ratio(wins, n).value,
                "upper_bound": Ratio(wins + unknown, n).value,
            },
            "generated_rate": _rate(generated, n),
            "judged_rate_of_generated": _rate(len(judged), generated),
            "failure_rates": {o: _rate(len(outcome[o]), n) for o in TECHNICAL_FAILURES},
            "abstention_rate_of_judged": _rate(abstained, len(judged)),
            "appropriate_abstentions": _rate(
                len(outcome["appropriate_abstention"]), abstained
            ),
        },
        "evidence": evidence,
        "not_coverable": {
            r["item"]: list(r["not_coverable"]["requirements"])
            for r in records
            if r.get("not_coverable") is not None
        },
        "completeness_funnel": funnel,
        "failure_labels": labels,
        "unmet_requirements_by_cause": lost,
        "chunks": {
            k: sum(c[k] for c in chunks) for k in ("retrieved", "included", "excluded")
        },
        "citation_references": {
            k: sum(c[k] for c in cited)
            for k in (
                "sources_resolved",
                "sources_unresolved",
                "occurrences_resolved",
                "occurrences_unresolved",
                "malformed",
            )
        },
        "tokens": _tokens(records),
        "latency_ms": _latency(records),
    }
