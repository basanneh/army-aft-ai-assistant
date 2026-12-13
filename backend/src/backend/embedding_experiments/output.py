"""Protected writing of the experiment report and its companions (AFT-010).

The JSON report goes through ingestion's ``check_output_path``: an existing
file is replaced only with ``overwrite`` *and* only if it is already a report
of this kind. The Markdown summary and optional ``.npy`` files are companions
named after the report; an existing companion is replaced only with
``overwrite`` and only beside an existing report, so a checkpoint, PDF,
notebook or unrelated file is never replaced.
"""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from backend.embedding_experiments.runner import REPORT_SCHEMA_VERSION
from backend.ingestion.cleaning import check_output_path, read_bounded_bytes
from backend.ingestion.metadata import ProtectedPathError, ensure_distinct_paths
from backend.ingestion.pdf_extractor import (
    InvalidExtractionFileError,
    parse_checkpoint_json,
    write_json_atomic,
)


def summary_path(report_path: Path) -> Path:
    return report_path.with_suffix(".md")


def embeddings_path(report_path: Path, run_id: str) -> Path:
    return report_path.with_name(f"{report_path.stem}.{run_id}.npy")


def _is_report(path: Path) -> bool:
    try:
        data = parse_checkpoint_json(read_bounded_bytes(path), str(path))
    except (OSError, InvalidExtractionFileError):
        return False
    return (
        isinstance(data, dict) and data.get("schema_version") == REPORT_SCHEMA_VERSION
    )


def _check_companion(
    path: Path, report: Path, protected: Sequence[Path], overwrite: bool
) -> None:
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file():
            raise ProtectedPathError(f"refusing to write {path}: not a regular file")
        if not overwrite:
            raise ProtectedPathError(
                f"refusing to write {path}: it already exists (use --overwrite)"
            )
        if not _is_report(report):
            raise ProtectedPathError(
                f"refusing to overwrite {path}: it is not beside an existing report"
            )
        ensure_distinct_paths(path, protected)
        return
    check_output_path(path, protected=protected)


def check_outputs(
    report: Path,
    run_ids: Sequence[str],
    *,
    protected: Sequence[Path],
    overwrite: bool,
    save_embeddings: bool,
) -> None:
    """Refuse before any work starts, so a long run never ends in a refusal.

    Raises:
        ProtectedPathError: Any output path is refused.
    """
    if report.suffix != ".json":
        raise ProtectedPathError(f"refusing to write {report}: report must be .json")
    companions = [summary_path(report)]
    if save_embeddings:
        companions += [embeddings_path(report, r) for r in run_ids]
    for path in companions:
        _check_companion(path, report, protected, overwrite)
    check_output_path(
        report,
        protected=protected,
        overwrite=overwrite,
        schema_version=REPORT_SCHEMA_VERSION,
    )


def _write_bytes_atomic(data: bytes, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_outputs(
    report: dict[str, Any],
    vectors: dict[str, np.ndarray],
    path: Path,
    *,
    save_embeddings: bool,
) -> list[Path]:
    """Write the companions first, then the report (call ``check_outputs`` first)."""
    written = []
    if save_embeddings:
        for run_id, array in vectors.items():
            target = embeddings_path(path, run_id)
            buffer = _npy_bytes(array)
            _write_bytes_atomic(buffer, target)
            written.append(target)
    target = summary_path(path)
    _write_bytes_atomic(render_summary(report).encode("utf-8"), target)
    written.append(target)
    written.append(write_json_atomic(report, path))
    return written


def _npy_bytes(array: np.ndarray) -> bytes:
    import io

    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


# --- summary --------------------------------------------------------------------


def _fmt(value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in rows]
    return lines


def render_summary(report: dict[str, Any]) -> str:
    """A short human-readable summary: numbers and ids only, no source text."""
    out = [
        "# AFT-010 Embedding Experiment Summary",
        "",
        f"Scope: {report['scope']}.",
        "Timings are single runs on one machine; they do not establish reliable "
        "performance differences.",
        "",
        "## Inputs",
        "",
    ]
    out += _table(
        ["File", "Strategy", "Chunks", "SHA-256"],
        [
            [i["file"], i["strategy"], i["chunks"], i["sha256"][:16]]
            for i in report["inputs"]
        ],
    )
    out += ["", "## Models", ""]
    out += _table(
        ["Key", "Model", "Revision", "License", "Dim", "Default seq", "Load s"],
        [
            [
                k,
                m["model_id"],
                m["revision"][:12],
                m["license"],
                m["dimensions"],
                m["default_seq_len"],
                m["load_seconds"],
            ]
            for k, m in report["models"].items()
        ],
    )
    out += ["", "## Token analysis", ""]
    rows = []
    for t in report["token_analysis"]:
        if "input_mode" not in t:
            continue
        for limit, lim in t["limits"].items():
            rows.append(
                [
                    t["model"],
                    t["strategy"],
                    t["input_mode"],
                    limit,
                    t["max"],
                    t["p95"],
                    t["total"],
                    lim["oversized"],
                    lim["discarded_if_truncated"],
                ]
            )
    out += _table(
        [
            "Model",
            "Strategy",
            "Input",
            "Limit",
            "Max",
            "p95",
            "Total",
            "Oversized",
            "Discarded",
        ],
        rows,
    )
    savings = [t for t in report["token_analysis"] if "normalization_savings" in t]
    out += [
        "",
        f"Normalization v{report['normalization']['version']}: "
        f"{report['normalization']['rule']}.",
        "",
    ]
    out += _table(
        ["Model", "Strategy", "Contextual tokens", "Normalized tokens", "Saved %"],
        [
            [
                s["model"],
                s["strategy"],
                s["normalization_savings"]["contextual_total"],
                s["normalization_savings"]["normalized_total"],
                s["normalization_savings"]["saved_pct"],
            ]
            for s in savings
        ],
    )
    out += ["", "## Runs", ""]
    run_rows = []
    for r in report["runs"]:
        c = r["config"]
        trunc = r.get("truncation", {})
        retrieval = r.get("retrieval", {})
        ident = retrieval.get("exercise_identity", {})
        evid = retrieval.get("answer_evidence", {})
        perf = r.get("performance", {})
        run_rows.append(
            [
                c["run_id"],
                c["model"],
                c["seq_len"],
                c["input_mode"],
                c["strategy"],
                r["status"],
                f"{trunc.get('oversized_chunks', '–')}/{trunc.get('discarded_tokens', '–')}"
                + (" (applied)" if trunc.get("applied") else ""),
                ident.get("hit@1"),
                ident.get("hit@5"),
                ident.get("mrr@5"),
                evid.get("hit@1"),
                evid.get("hit@5"),
                evid.get("mrr@5"),
                retrieval.get("evidence_completeness", {}).get("complete@5"),
                retrieval.get("contents_interference", {}).get(
                    "mean_contents_chunks_in_top5"
                ),
                perf.get("document_encode", {}).get("seconds"),
                perf.get("query_encode", {}).get("median_ms"),
            ]
        )
    out += _table(
        [
            "Run",
            "Model",
            "Seq",
            "Input",
            "Chunks",
            "Status",
            "Oversized/discarded",
            "Id H@1",
            "Id H@5",
            "Id MRR@5",
            "Ev H@1",
            "Ev H@5",
            "Ev MRR@5",
            "Complete@5",
            "Contents/top5",
            "Encode s",
            "Query ms",
        ],
        run_rows,
    )
    out += [
        "",
        "Id = exercise identity (section). Ev = any labelled answer-evidence "
        "chunk. Complete@5 = every required evidence group in the top 5. "
        "Contents/top5 = mean table-of-contents chunks in the top 5. None of "
        "these measures answer correctness.",
        "",
    ]
    out += ["## Per-query ranks (identity / evidence, * = evidence incomplete)", ""]
    ok = [r for r in report["runs"] if r["status"] == "ok"]
    if ok:
        ids = [q["id"] for q in ok[0]["retrieval"]["per_query"]]
        out += _table(
            ["Query", *[r["config"]["run_id"] for r in ok]],
            [
                [
                    qid,
                    *[
                        f"{_fmt(q['identity_rank'])} / "
                        f"{_fmt(q['evidence_rank']) if q['evidence_labelled'] else 'n/l'}"
                        f"{'*' if q['evidence_complete'] is False else ''}"
                        for r in ok
                        for q in r["retrieval"]["per_query"]
                        if q["id"] == qid
                    ],
                ]
                for qid in ids
            ],
        )
        out += ["", "– = not in top 5; n/l = no evidence label for that chunking."]
        out += ["", "## Answer visibility (answer end inside the token window?)", ""]
        out += _table(
            [
                "Run",
                "Query",
                "Seq",
                "Answer ends at token",
                "Visible",
                "Retrieved rank",
            ],
            [
                [
                    r["config"]["run_id"],
                    q["id"],
                    v.get("seq_len"),
                    v.get("answer_end_token"),
                    v.get("visible_to_model"),
                    v.get("retrieved_rank"),
                ]
                for r in ok
                for q in r["retrieval"]["per_query"]
                for v in q["answer_visibility"]
            ],
        )
        out += [
            "",
            "A chunk whose answer was cut from the embedding input can still be "
            "retrieved; it remains relevant because the original chunk holds the answer.",
        ]
    for r in report["runs"]:
        if r["warnings"]:
            out += ["", f"Warning {r['config']['run_id']}: " + "; ".join(r["warnings"])]
    env = report["environment"]
    out += [
        "",
        "## Environment",
        "",
        f"{env['cpu']}, {env['logical_cpus']} logical CPUs, {env['memory_gib']} GiB; "
        f"Python {env['python']}; "
        + ", ".join(f"{k} {v}" for k, v in env["versions"].items()),
        "",
    ]
    return "\n".join(out)
