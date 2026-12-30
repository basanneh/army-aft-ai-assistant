"""Scores a finished run's saved judge replies again, offline (AFT-040).

For a changed validation rule or formula: answers, contexts, retrieval
measurements and judge replies are taken from the run log exactly as they were
recorded. Nothing is retrieved, generated or judged again, and the log is only
read. The result is a new, separately named report that says it is a replay.

A replay cannot apply a changed rubric, prompt or dataset: those would need new
judge calls, so a log that used other ones is refused.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

from backend.evaluation.budget import Limits
from backend.evaluation.golden import GoldenDataset, GoldenQuery
from backend.evaluation.judge import (
    JudgeOutputError,
    build_case,
    judge_identity,
    judgment_counts,
    judgment_dict,
    parse_judgment,
    quoted_share,
)
from backend.evaluation.rag_metrics import FORMULAS, METRICS_VERSION
from backend.evaluation.rag_report import (
    _table,
    build_baseline_report,
    render_baseline,
)
from backend.evaluation.rag_runner import final_record, require_development
from backend.evaluation.run_log import RunLog, RunLogError, config_sha256

UNREPLAYABLE = ("stopped_early:", "provider:", "interrupted")
"""Judge failures without a complete reply. No rule change can recover them."""


def replay(path: Path, dataset: GoldenDataset, dataset_sha256: str) -> dict[str, Any]:
    """The corrected report of a finished run.

    Raises:
        RunLogError: The log is damaged, unfinished, not a baseline run, or was
            made with another dataset, rubric, judge prompt or schema.
    """
    require_development(dataset)
    raw = path.read_bytes()
    if not raw.endswith(b"\n"):
        # RunLog.load would repair it, and a replay must not change the log.
        raise RunLogError("the run log is cut off; a replay does not repair it")
    log = RunLog.load(path)
    config = log.config
    if log.header["kind"] != "baseline":
        raise RunLogError("only a baseline run can be replayed")
    if config["dataset"]["sha256"] != dataset_sha256:
        raise RunLogError("the run used another dataset")
    if any(config["judge"].get(k) != v for k, v in judge_identity().items()):
        raise RunLogError("the run used another rubric, judge prompt or schema")
    finished = {e["item"]: e for e in log.events if e["type"] == "finished"}
    if set(finished) != set(config["dataset"]["query_ids"]):
        raise RunLogError("the run is not finished")

    limits = next(e["limits"] for e in reversed(log.events) if e["type"] == "session")
    ledger = log.ledger(
        Limits(
            Decimal(limits["max_usd"]),
            limits["max_generator_calls"],
            limits["max_judge_calls"],
        )
    )
    original = build_baseline_report(log, ledger)

    queries = {q.query_id: q for q in dataset.queries}
    events = [
        {**e, "record": _again(queries[e["item"]], e)} if e["type"] == "finished" else e
        for e in log.events
    ]
    corrected_config = {**config, "metrics_version": METRICS_VERSION}
    events[0] = {
        **log.header,
        "config": corrected_config,
        "config_sha256": config_sha256(corrected_config),
    }
    # In memory only: nothing is ever appended to this object.
    report = build_baseline_report(RunLog(path, events), ledger)
    report["report"] = "AFT-040 baseline RAG evaluation, offline replay"
    report["replay"] = {
        "source_log": path.name,
        "source_log_sha256": hashlib.sha256(raw).hexdigest(),
        "original_config_sha256": log.header["config_sha256"],
        "original_metrics_version": config["metrics_version"],
        "metrics_version": METRICS_VERSION,
        "new_generator_calls": 0,
        "new_judge_calls": 0,
    }
    report["comparison"] = _comparison(original, report)
    return report


def _again(query: GoldenQuery, event: Mapping[str, Any]) -> dict[str, Any]:
    old = event["record"]
    failure = old["judge"]["failure"]
    if not old["called"]["judge"]:
        return final_record(old, outcome=old["outcome"])
    judge = {
        "counts": None,
        "failure": failure,
        "judgment": None,
        "quoted_share": None,
        "usage": old["usage"]["judge"],
        "latency_ms": old["latency_ms"]["judge"],
        "model": old["reported_models"]["judge"],
    }
    if failure is None or not failure.startswith(UNREPLAYABLE):
        case = build_case(
            query,
            answer=old["answer"],
            context=old["context"],
            source_ids=old["source_ids"],
        )
        try:
            judgment = parse_judgment(event["judge_reply"], case)
        except JudgeOutputError as error:
            judge["failure"] = error.code
        else:
            judge.update(
                counts=judgment_counts(judgment, case),
                failure=None,
                judgment=judgment_dict(judgment),
                quoted_share=quoted_share(judgment, case),
            )
    return final_record(old, judge=judge)


def _comparison(old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    def view(report: Mapping[str, Any]) -> dict[str, Any]:
        agg = report["aggregate"]
        return {
            "counts": agg["counts"],
            "outcomes": {o: v["count"] for o, v in agg["outcomes"].items()},
            "metrics": {
                name: {
                    k: agg["quality_when_scored"][name][k]
                    for k in ("macro", "micro", "numerator", "denominator", "scored")
                }
                for name in FORMULAS
            },
            "complete_answers": agg["quality_when_scored"]["complete_answers"],
            "strict_success": agg["system"]["strict_success"],
            "unmet_requirements_by_cause": agg["unmet_requirements_by_cause"],
        }

    changed = [
        {
            "item": a["item"],
            "outcome": [a["outcome"], b["outcome"]],
            "strict_success": [a["strict_success"], b["strict_success"]],
            "judge_failure": [a["judge"]["failure"], b["judge"]["failure"]],
        }
        for a, b in zip(old["questions"], new["questions"], strict=True)
        if a != b
    ]
    return {"original": view(old), "corrected": view(new), "changed_questions": changed}


def _strict(value: bool | None) -> str:
    return {True: "yes", False: "no", None: "undetermined"}[value]


def render_replay(report: Mapping[str, Any]) -> str:
    source, c = report["replay"], report["comparison"]
    old, new = c["original"], c["corrected"]

    def metric(m: Mapping[str, Any]) -> list[Any]:
        return [m["macro"], m["micro"], f"{m['numerator']}/{m['denominator']}"]

    def ratio(m: Mapping[str, Any]) -> str:
        return f"{m['numerator']}/{m['denominator']}"

    s_old, s_new = old["strict_success"], new["strict_success"]
    rows = [
        *([f"count: {k}", v, new["counts"][k]] for k, v in old["counts"].items()),
        *(
            [f"outcome: {k}", v, new["outcomes"][k]]
            for k, v in old["outcomes"].items()
            if v or new["outcomes"][k]
        ),
        [
            "complete answers",
            ratio(old["complete_answers"]),
            ratio(new["complete_answers"]),
        ],
        *(
            [f"strict success: {k}", s_old[k], s_new[k]]
            for k in (
                "successes",
                "failures",
                "undetermined",
                "lower_bound",
                "upper_bound",
            )
        ),
        *(
            [f"unmet requirements: {k}", v, new["unmet_requirements_by_cause"][k]]
            for k, v in old["unmet_requirements_by_cause"].items()
        ),
    ]
    was, now = source["original_metrics_version"], source["metrics_version"]
    lines = [
        "# AFT-040 baseline RAG evaluation: corrected offline replay",
        "",
        f"> **Offline replay, not a new run.** The saved judge replies of "
        f"`{source['source_log']}` were validated and scored again with metrics "
        f"{now} instead of {was}. No answer was generated, nothing was retrieved "
        "or judged again, and no call was made. The original report stays the "
        "recorded evaluation. Tokens, costs and latencies below are the original "
        "run's.",
        "",
        f"Source log SHA-256: `{source['source_log_sha256']}`",
        "",
        "## Original and corrected",
        "",
        *_table(["", f"Original ({was})", f"Corrected ({now})"], rows),
        *_table(
            [
                "Metric",
                "Original macro",
                "micro",
                "counts",
                "scored",
                "Corrected macro",
                "micro",
                "counts",
                "scored",
            ],
            [
                [
                    name,
                    *metric(m),
                    m["scored"],
                    *metric(new["metrics"][name]),
                    new["metrics"][name]["scored"],
                ]
                for name, m in old["metrics"].items()
            ],
        ),
        *_table(
            ["Changed question", "Outcome", "Strict success", "Judge failure"],
            [
                [
                    q["item"],
                    " > ".join(q["outcome"]),
                    " > ".join(_strict(v) for v in q["strict_success"]),
                    " > ".join(v or "none" for v in q["judge_failure"]),
                ]
                for q in c["changed_questions"]
            ],
        ),
        "# Corrected report",
    ]
    return "\n".join(lines) + "\n" + render_baseline(report).split("\n", 1)[1]
