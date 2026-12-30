"""JSON and Markdown reports of AFT-040 runs, built from the run log only.

A report can be written at any point of a run: questions that have not
finished are listed, never counted as results. Evidence text and judge replies
stay in the log; answers are included because reviewing them needs them.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from backend.evaluation.budget import (
    MODEL_PRICES,
    PRICES_SOURCE,
    PRICES_VERIFIED_ON,
    Ledger,
)
from backend.evaluation.judge_calibration import ANNOTATION_SOURCES
from backend.evaluation.rag_metrics import OUTCOMES, UNMET_CAUSES, aggregate_records
from backend.evaluation.run_log import RunLog, now
from backend.ingestion.pdf_extractor import write_json_atomic

LIMITATIONS = (
    "Semantic scores are automated labels from one LLM judge, not "
    "human-verified results. The judge can be wrong, inconsistent between runs, "
    "influenced by text it evaluates, or biased toward answers from its own model "
    "family: generator and judge are both Claude models.",
    "Schema-constrained output guarantees the structure of a judgment. It does "
    "not guarantee that labels are right or that every claim was found.",
    "Correctness is judged against the question's reference excerpts only. A "
    "true statement outside them is unverifiable, not contradicted, and "
    "prevents strict success.",
    "The development set has no question known to be unanswerable from the "
    "publication, so performance on unanswerable questions is not measured. An "
    "appropriate abstention here means that retrieval did not supply the answer; "
    "it is still an end-to-end failure.",
    "Evidence completeness requires the labelled excerpts to be covered in full; "
    "the same fact stated elsewhere does not count.",
    "Thirty development questions on one publication, one run, no confidence "
    "intervals. The holdout was not used.",
    "Latency is application-level (service timings plus citation resolution), "
    "local and sequential. It is not HTTP request latency.",
    "Costs are estimates from list prices, not the provider's bill.",
)


def _costs(ledger: Ledger) -> dict[str, Any]:
    return {
        **ledger.as_dict(),
        "prices_usd_per_million_tokens": {
            model: {"input": str(p.input), "output": str(p.output)}
            for model, p in MODEL_PRICES.items()
        },
        "prices_source": PRICES_SOURCE,
        "prices_verified_on": PRICES_VERIFIED_ON,
        "note": "Estimates from list prices, not the provider's bill.",
    }


def build_baseline_report(log: RunLog, ledger: Ledger) -> dict[str, Any]:
    config = log.config
    finished = log.items("finished")
    order = config["dataset"]["query_ids"]
    records = [finished[i] for i in order if i in finished]
    waiting = [i for i in log.items("generated") if i not in finished]
    stops = [e["reason"] for e in log.events if e["type"] == "stopped"]
    return {
        "report": "AFT-040 baseline RAG evaluation",
        "generated_at": now(),
        "run": {
            "log": log.path.name,
            "started_at": log.header["created_at"],
            "config_sha256": log.header["config_sha256"],
            "complete": len(records) == len(order),
            "simulated": config["simulated"],
            "stops": stops,
            "failed_attempts": log.failed_attempts(),
            "awaiting_judgment": waiting,
            "not_attempted": [
                i for i in order if i not in finished and i not in waiting
            ],
        },
        "configuration": config,
        "human_review": {
            "reviewed": sum(r["human_review"] != "not_reviewed" for r in records),
            "not_reviewed": sum(r["human_review"] == "not_reviewed" for r in records),
        },
        "aggregate": aggregate_records(records, planned=len(order)),
        "costs": _costs(ledger),
        "questions": [{k: v for k, v in r.items() if k != "context"} for r in records],
        "limitations": list(LIMITATIONS),
    }


def write_report(directory: Path, name: str, report: dict[str, Any], text: str) -> str:
    """Write ``<name>-report-<n>`` with the first unused number, so an earlier
    report is never replaced. Returns the name used."""
    directory.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        stem = f"{name}-report-{n}"
        markdown, data = directory / f"{stem}.md", directory / f"{stem}.json"
        if not data.exists():
            with contextlib.suppress(FileExistsError):
                file = markdown.open("x", encoding="utf-8")
                break
        n += 1
    try:
        with file:
            file.write(text)
        write_json_atomic(report, data)
    except BaseException:
        # The JSON file marks a complete report.
        with contextlib.suppress(OSError):
            markdown.unlink(missing_ok=True)
        raise
    return stem


# --- Markdown --------------------------------------------------------------------


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(_cell(_fmt(c)) for c in row) + " |" for row in rows),
        "",
    ]


def _attempt_lines(run: Mapping[str, Any]) -> list[str]:
    """Recoverable failures: they stopped a session but finished no item."""
    if not run["failed_attempts"]:
        return []
    return [
        "## Recoverable failures",
        "",
        "Each one stopped a session and left its item open for the next.",
        "",
        *_table(
            ["Item", "Stage", "Error", "Stop reason", "Finished later"],
            [
                [
                    a["item"],
                    a["stage"],
                    a["error"],
                    a["reason"],
                    "yes" if a["finished_later"] else "no",
                ]
                for a in run["failed_attempts"]
            ],
        ),
    ]


def _cost_lines(costs: Mapping[str, Any]) -> list[str]:
    rows = [
        [
            role,
            costs["calls"][role],
            costs["rejected_calls"][role],
            costs["limits"][f"max_{role}_calls"],
            e["from_reported_tokens"],
            e["reserved_for_unknown_usage"],
        ]
        for role, e in costs["estimated_usd"].items()
    ]
    return [
        "## Estimated cost (USD, not the provider's bill)",
        "",
        *_table(
            [
                "Role",
                "Calls",
                "Of these, rejected",
                "Limit",
                "From reported tokens",
                "Reserved, usage unknown",
            ],
            rows,
        ),
        f"Total {costs['estimated_usd_total']} of a {costs['limits']['max_usd']} limit. "
        f"Prices: {costs['prices_source']} ({costs['prices_verified_on']}).",
        "",
    ]


def render_baseline(report: Mapping[str, Any]) -> str:
    run, agg, config = report["run"], report["aggregate"], report["configuration"]
    counts, system = agg["counts"], agg["system"]
    strict = system["strict_success"]
    lines = ["# AFT-040 baseline RAG evaluation", ""]
    if run["simulated"]:
        lines += [
            "> **Simulated providers.** This run checks the harness. Its scores "
            "measure nothing.",
            "",
        ]
    if not run["complete"]:
        lines += [
            f"> **Partial report:** {counts['attempted']} of {counts['planned']} "
            f"questions finished. Stops: {', '.join(run['stops']) or 'none recorded'}.",
            "",
        ]
    lines += [
        "Semantic scores are **automated**, not human-verified "
        f"({report['human_review']['reviewed']} of {counts['attempted']} answers "
        "reviewed).",
        "",
        "## Configuration",
        "",
        f"- Run log: `{run['log']}`, configuration `{run['config_sha256'][:16]}…`",
        *(
            f"- {key}: `{ {k: v for k, v in value.items() if k != 'query_ids'} if isinstance(value, dict) else value }`"
            for key, value in config.items()
        ),
        "",
        *_attempt_lines(run),
        "## Counts",
        "",
        *_table(["Count", "Questions"], [[k, v] for k, v in counts.items()]),
        "## Outcomes",
        "",
        *_table(
            ["Outcome", "Meaning", "Count", "Questions"],
            [
                [o, OUTCOMES[o], v["count"], ", ".join(v["items"]) or "-"]
                for o, v in agg["outcomes"].items()
            ],
        ),
        "## Quality of scored answers (conditional)",
        "",
        "Macro: each question weighs the same. Micro: numerator / denominator.",
        "",
        *_table(
            ["Metric", "Formula", "Macro", "Micro", "Counts", "Scored", "Excluded"],
            [
                [
                    name,
                    m["formula"],
                    m["macro"],
                    m["micro"],
                    f"{m['numerator']}/{m['denominator']}",
                    m["scored"],
                    "; ".join(f"{why}: {len(i)}" for why, i in m["excluded"].items())
                    or "-",
                ]
                for name, m in agg["quality_when_scored"].items()
                if name != "complete_answers"
            ],
        ),
        "## System results over all attempted questions",
        "",
        f"- Strict success: {strict['successes']} of {strict['attempted']} "
        f"({_fmt(strict['lower_bound'])}); {strict['undetermined']} undetermined "
        f"because of judge failures (at most {_fmt(strict['upper_bound'])})",
        *(
            f"- {label}: {r['numerator']}/{r['denominator']} ({_fmt(r['value'])})"
            for label, r in (
                ("Generated", system["generated_rate"]),
                ("Judged, of generated", system["judged_rate_of_generated"]),
                (
                    "Complete answers, of judged",
                    agg["quality_when_scored"]["complete_answers"],
                ),
                ("Abstentions, of judged", system["abstention_rate_of_judged"]),
                (
                    "Appropriate for the supplied context, of abstentions",
                    system["appropriate_abstentions"],
                ),
            )
        ),
        "",
        "## Retrieved evidence, retained evidence and answer completeness",
        "",
        *_table(
            ["Stage", "Complete questions", "Req. satisfaction", "Coverage"],
            [
                [
                    stage,
                    f"{e['evidence_complete']['numerator']}/"
                    f"{e['evidence_complete']['denominator']}",
                    e["requirement_satisfaction_macro"],
                    e["essential_coverage_macro"],
                ]
                for stage, e in agg["evidence"].items()
            ],
        ),
        *_table(
            ["Path of judged questions", "Count"],
            [[k, v] for k, v in sorted(agg["completeness_funnel"].items())],
        ),
        "Unmet requirements by cause: "
        + ", ".join(f"{k} {v}" for k, v in agg["unmet_requirements_by_cause"].items())
        + ".",
        "",
        *(f"- `{cause}`: {meaning}" for cause, meaning in UNMET_CAUSES.items()),
        "",
        "Not in the evidence table, because the collection does not hold all of "
        "their evidence: "
        + (
            "; ".join(f"{i} ({', '.join(r)})" for i, r in agg["not_coverable"].items())
            or "none"
        )
        + ".",
        "",
        "## Failure labels",
        "",
        *_table(
            ["Label", "Count", "Questions"],
            [
                [k, len(v), ", ".join(v)]
                for k, v in sorted(agg["failure_labels"].items())
            ],
        ),
        "## Citations and chunks",
        "",
        *_table(
            ["Count", "Total"],
            [
                *agg["citation_references"].items(),
                *((f"chunks {k}", v) for k, v in agg["chunks"].items()),
            ],
        ),
        "## Tokens (calls that reported usage)",
        "",
        *_table(
            ["Role", "Calls", "Unknown usage", "Input", "Output"],
            [
                [
                    role,
                    t["calls"],
                    t["calls_with_unknown_usage"],
                    t["input_tokens"],
                    t["output_tokens"],
                ]
                for role, t in agg["tokens"].items()
            ],
        ),
        "## Latency (ms)",
        "",
        *_table(
            ["Stage", "Samples", "Median", "P95"],
            [
                [stage, v["samples"], v["median"], v["p95"]]
                for stage, v in agg["latency_ms"].items()
            ],
        ),
        *_cost_lines(report["costs"]),
        "## Per question",
        "",
        *_table(
            [
                "Question",
                "Outcome",
                "Strict",
                "Correct (all)",
                "Grounded",
                "Requirements",
                "Cit. support",
                "Labels",
            ],
            [
                [
                    q["item"],
                    q["outcome"],
                    {True: "yes", False: "no", None: "undetermined"}[
                        q["strict_success"]
                    ],
                    *(
                        "n/a"
                        if (m := q["metrics"][name]) is None or m["value"] is None
                        else f"{m['numerator']}/{m['denominator']}"
                        for name in (
                            "correctness_all_claims",
                            "groundedness",
                            "requirement_completeness",
                            "citation_support",
                        )
                    ),
                    ", ".join(q["failure"]["labels"]) or "-",
                ]
                for q in report["questions"]
            ],
        ),
        "## Limitations",
        "",
        *(f"- {item}" for item in report["limitations"]),
    ]
    return "\n".join(lines) + "\n"


def build_calibration_report(
    log: RunLog, ledger: Ledger, agreement: Mapping[str, Any]
) -> dict[str, Any]:
    finished = log.items("finished")
    order = log.config["calibration"]["example_ids"]
    return {
        "report": "AFT-040 judge calibration",
        "generated_at": now(),
        "run": {
            "log": log.path.name,
            "started_at": log.header["created_at"],
            "config_sha256": log.header["config_sha256"],
            "complete": len(finished) == len(order),
            "simulated": log.config["simulated"],
            "stops": [e["reason"] for e in log.events if e["type"] == "stopped"],
            "failed_attempts": log.failed_attempts(),
            "not_attempted": [i for i in order if i not in finished],
        },
        "configuration": log.config,
        "annotation_note": ANNOTATION_SOURCES[log.config["annotations"]["source"]],
        "agreement": dict(agreement),
        "judge_failures": {
            i: r["failure"] for i, r in finished.items() if r["failure"] is not None
        },
        "costs": _costs(ledger),
        "examples": finished,
        "limitations": [
            "Constructed examples, kept apart from the 30-question baseline.",
            "Few labels per category: agreement is an indication, not a validated "
            "error rate.",
        ],
    }


def render_calibration(report: Mapping[str, Any]) -> str:
    run, result = report["run"], report["agreement"]
    lines = ["# AFT-040 judge calibration", ""]
    if run["simulated"]:
        lines += ["> **Simulated judge.** The agreement below measures nothing.", ""]
    source = report["configuration"]["annotations"]
    judge = report["configuration"]["judge"]
    lines += [
        f"> **Annotations: {source['source']}** (`{source['labelled_by']}`). "
        f"{report['annotation_note']} The figures show agreement with these "
        "annotations, not the judge's accuracy.",
        "",
        f"Rubric `{judge['prompt']}`, metrics "
        f"{report['configuration']['metrics_version']}.",
        "",
        f"{result['examples_judged']} of {result['examples']} examples have a valid "
        f"judgment. Judge failures: {report['judge_failures'] or 'none'}. "
        f"Not finished: {', '.join(run['not_attempted']) or 'none'}.",
        "",
        *_attempt_lines(run),
        *_table(
            ["Category", "Agreement", "Agreed", "Compared", "Judge more favourable"],
            [
                [
                    name,
                    c["agreement"],
                    c["agreed"],
                    c["compared"],
                    c["judge_more_favourable"],
                ]
                for name, c in result["categories"].items()
            ],
        ),
        "## Disagreements",
        "",
        *_table(
            ["Category", "Example", "Label", "Annotation", "Judge"],
            [
                [name, d["example_id"], d["label"], d["annotation"], d["judge"]]
                for name, c in result["categories"].items()
                for d in c["disagreements"]
            ],
        ),
        *_cost_lines(report["costs"]),
        *(f"- {item}" for item in report["limitations"]),
    ]
    return "\n".join(lines) + "\n"
