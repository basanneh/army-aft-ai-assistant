"""Protected writing of the experiment report and its companions (AFT-010).

The JSON report goes through ingestion's ``check_output_path``: an existing
file is replaced only with ``overwrite`` *and* only if it is already a report
of this kind (schema 1 or 2). The Markdown summary and optional ``.npy`` files
are companions named after the report.

Ownership of a companion is established **only by a manifest**, never by its
name or format: the ``artifacts`` section of the previous report (schema 2),
or the write journal ``.<stem>.pending.json``. A file is owned if a manifest
lists its exact name with the sha256 it still has. Only owned files are
replaced or removed, and ownership is checked again just before each such
step. An unlisted file is never replaced or deleted: a target is refused, and
any other file is left in place and named in the report.

Writing order: the journal (listing every owned and every new file with its
sha256), then the ``.npy`` files, the summary, the removal of stale owned
companions, the report (the completion manifest) and, last, the removal of the
journal. Each file is replaced atomically; the set of files is not. After an
interruption the journal still proves ownership, so a rerun with
``--overwrite`` can recover. The journal does not make concurrent runs safe:
two processes writing the same output at once are not supported.
"""

import contextlib
import hashlib
import json
import logging
import os
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from backend.embedding_experiments.config import MATRICES
from backend.embedding_experiments.runner import (
    REPLACEABLE_REPORT_SCHEMAS,
    REPORT_SCHEMA_VERSION,
)
from backend.ingestion.cleaning import check_output_path, read_bounded_bytes
from backend.ingestion.metadata import ProtectedPathError, ensure_distinct_paths
from backend.ingestion.pdf_extractor import (
    InvalidExtractionFileError,
    parse_checkpoint_json,
    write_json_atomic,
)

logger = logging.getLogger(__name__)

JOURNAL_SCHEMA_VERSION = "aft-010-embedding-pending/1"
KNOWN_RUN_IDS = tuple(sorted({r.run_id for m in MATRICES.values() for r in m}))
_SHA256 = re.compile(r"[0-9a-f]{64}")
ARTIFACTS_NOTE = (
    "each file is replaced atomically, the set is not; a companion is part of "
    "this report only if it is listed here with a matching sha256"
)


def summary_path(report_path: Path) -> Path:
    return report_path.with_suffix(".md")


def embeddings_path(report_path: Path, run_id: str) -> Path:
    return report_path.with_name(f"{report_path.stem}.{run_id}.npy")


def journal_path(report_path: Path) -> Path:
    return report_path.with_name(f".{report_path.stem}.pending.json")


def _temporary(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp")


def _companions(report: Path, run_ids: Iterable[str]) -> dict[str, Path]:
    """Every companion name this report may own, by file name."""
    paths = [summary_path(report)]
    paths += [embeddings_path(report, r) for r in sorted({*KNOWN_RUN_IDS, *run_ids})]
    return {p.name: p for p in paths}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _schema_version(path: Path) -> str | None:
    try:
        data = parse_checkpoint_json(read_bounded_bytes(path), str(path))
    except (OSError, InvalidExtractionFileError):
        return None
    return data.get("schema_version") if isinstance(data, dict) else None


# --- manifests -----------------------------------------------------------------


def _entries(
    items: Any, allowed: dict[str, Path], source: Path
) -> list[tuple[str, str]]:
    """Validate manifest entries: [(file name, sha256)], strictly."""
    if not isinstance(items, list):
        raise ProtectedPathError(f"refusing to use {source}: malformed manifest")
    entries = []
    for item in items:
        name = item.get("file") if isinstance(item, dict) else None
        digest = item.get("sha256") if isinstance(item, dict) else None
        if (
            not isinstance(name, str)
            or name not in allowed  # also excludes paths, "..", absolute names
            or not isinstance(digest, str)
            or not _SHA256.fullmatch(digest)
        ):
            raise ProtectedPathError(
                f"refusing to use {source}: manifest entry {item!r} is not an "
                "expected companion with a sha256"
            )
        entries.append((name, digest))
    return entries


def _owned_records(report: Path, run_ids: Iterable[str]) -> dict[str, set[str]]:
    """File name -> sha256 values that a manifest proves this output wrote.

    Raises:
        ProtectedPathError: The journal is not a regular journal file, or a
            manifest is malformed.
    """
    allowed = _companions(report, run_ids)
    owned: dict[str, set[str]] = {}
    sources = []
    if (
        report.is_file()
        and not report.is_symlink()
        and _schema_version(report) == REPORT_SCHEMA_VERSION
    ):
        artifacts = parse_checkpoint_json(read_bounded_bytes(report), str(report))
        artifacts = artifacts.get("artifacts")
        if artifacts is not None:
            if not isinstance(artifacts, dict):
                raise ProtectedPathError(f"refusing to use {report}: bad artifacts")
            embeddings = artifacts.get("embeddings", [])
            if not isinstance(embeddings, list):
                raise ProtectedPathError(f"refusing to use {report}: bad artifacts")
            summary = artifacts.get("summary")
            sources.append(([summary, *embeddings] if summary else embeddings, report))
    journal = journal_path(report)
    if journal.exists() or journal.is_symlink():
        if journal.is_symlink() or not journal.is_file():
            raise ProtectedPathError(f"refusing to use {journal}: not a regular file")
        try:
            data = json.loads(read_bounded_bytes(journal))
        except (OSError, ValueError):
            data = None
        if (
            not isinstance(data, dict)
            or data.get("schema_version") != JOURNAL_SCHEMA_VERSION
            or data.get("report") != report.name
        ):
            raise ProtectedPathError(
                f"refusing to use {journal}: not a write journal for {report.name}; "
                "move or delete it yourself"
            )
        sources.append((data.get("owned"), journal))
    for items, source in sources:
        for name, digest in _entries(items, allowed, source):
            owned.setdefault(name, set()).add(digest)
    return owned


def _is_owned(path: Path, owned: dict[str, set[str]]) -> bool:
    """Regular, singly linked, and its current sha256 is in a manifest."""
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        return False
    return _sha256(path) in owned.get(path.name, set())


def _not_owned(path: Path) -> ProtectedPathError:
    return ProtectedPathError(
        f"refusing to replace {path}: it is not listed with its current sha256 in "
        "any manifest of this report, so it may not be ours; move or delete it "
        "yourself, or choose another --output"
    )


# --- preflight -----------------------------------------------------------------


def _check_no_temporary(path: Path) -> None:
    temporary = _temporary(path)
    if temporary.exists() or temporary.is_symlink():
        raise ProtectedPathError(
            f"refusing to write {path}: temporary file {temporary} exists (left "
            "over from an interrupted run?); remove it first"
        )


def check_outputs(
    report: Path,
    run_ids: Sequence[str],
    *,
    protected: Sequence[Path],
    overwrite: bool,
    save_embeddings: bool,
) -> None:
    """Refuse before any work starts, so a long run never ends in a refusal.

    Creates nothing: a refused request leaves no directory behind.

    Raises:
        ProtectedPathError: Any output path is refused.
    """
    if report.suffix != ".json":
        raise ProtectedPathError(f"refusing to write {report}: report must be .json")
    existing = _schema_version(report) if report.exists() else None
    check_output_path(
        report,
        protected=protected,
        overwrite=overwrite,
        schema_version=existing
        if existing in REPLACEABLE_REPORT_SCHEMAS
        else REPORT_SCHEMA_VERSION,
    )
    journal = journal_path(report)
    ensure_distinct_paths(journal, protected)
    _check_no_temporary(journal)
    if (journal.exists() or journal.is_symlink()) and not overwrite:
        raise ProtectedPathError(
            f"refusing to write {report}: {journal} shows an interrupted write; "
            "rerun with --overwrite to recover"
        )
    owned = _owned_records(report, run_ids)
    targets = [summary_path(report)]
    if save_embeddings:
        targets += [embeddings_path(report, r) for r in run_ids]
    for path in targets:
        ensure_distinct_paths(path, protected)
        _check_no_temporary(path)
        if not (path.exists() or path.is_symlink()):
            continue
        if path.is_symlink() or not path.is_file():
            raise ProtectedPathError(f"refusing to write {path}: not a regular file")
        if not overwrite:
            raise ProtectedPathError(
                f"refusing to write {path}: it already exists (use --overwrite)"
            )
        if not _is_owned(path, owned):
            raise _not_owned(path)


# --- writing -------------------------------------------------------------------


def _write_bytes_atomic(data: bytes, path: Path) -> None:
    """Write via a new temporary sibling, removed again on any failure."""
    temporary = _temporary(path)
    with open(temporary, "xb") as handle:  # never reuses a leftover file
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            with contextlib.suppress(OSError):
                temporary.unlink()
            raise
    try:
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise


def _replace_owned(data: bytes, path: Path, owned: dict[str, set[str]]) -> None:
    """Write ``path``; an existing file is replaced only if it is owned."""
    if (path.exists() or path.is_symlink()) and not _is_owned(path, owned):
        raise _not_owned(path)
    _write_bytes_atomic(data, path)


def write_outputs(
    report: dict[str, Any],
    vectors: dict[str, np.ndarray],
    path: Path,
    *,
    save_embeddings: bool,
) -> list[Path]:
    """Write the journal, companions and report (call ``check_outputs`` first).

    Adds ``artifacts`` to ``report``: every file written with its sha256 (and
    for embeddings the run's collection fingerprint), stale owned companions
    removed, and unlisted files that were left in place.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    run_ids = [r["config"]["run_id"] for r in report["runs"]]
    owned = _owned_records(path, run_ids)  # rechecked now, not trusted from preflight
    fingerprints = {r["config"]["run_id"]: r.get("fingerprint") for r in report["runs"]}

    planned: list[tuple[Path, bytes, dict[str, Any]]] = []
    if save_embeddings:
        for run_id, array in vectors.items():
            data = _npy_bytes(array)
            planned.append(
                (
                    embeddings_path(path, run_id),
                    data,
                    {
                        "run_id": run_id,
                        "bytes": len(data),
                        "shape": list(array.shape),
                        "dtype": str(array.dtype),
                        "fingerprint": fingerprints.get(run_id),
                    },
                )
            )
    summary = render_summary(report).encode("utf-8")
    planned.append((summary_path(path), summary, {}))
    new = {p.name: hashlib.sha256(d).hexdigest() for p, d, _ in planned}

    others = [
        p
        for name, p in _companions(path, run_ids).items()
        if name not in new and (p.exists() or p.is_symlink())
    ]
    stale = [p for p in others if _is_owned(p, owned)]
    unlisted = [p for p in others if p not in stale]

    journal = {
        "schema_version": JOURNAL_SCHEMA_VERSION,
        "report": path.name,
        "note": "write in progress; proves ownership for recovery, see output.py",
        "owned": [
            {"file": name, "sha256": digest}
            for name, digests in sorted(owned.items())
            for digest in sorted(digests)
        ]
        + [{"file": name, "sha256": digest} for name, digest in sorted(new.items())],
    }
    journal_file = journal_path(path)
    _write_bytes_atomic(json.dumps(journal, indent=2).encode("utf-8"), journal_file)

    written = []
    for target, data, _ in planned:
        _replace_owned(data, target, owned)
        written.append(target)
    removed = []
    for target in stale:
        if not _is_owned(target, owned):  # recheck just before deleting
            raise _not_owned(target)
        target.unlink()
        removed.append(target.name)
        logger.info("Removed stale companion %s (listed in a manifest)", target)
    for target in unlisted:
        logger.warning(
            "Left %s in place: it is not listed in any manifest, so it is not part "
            "of this report; move or delete it yourself if it is stale",
            target,
        )

    report["artifacts"] = {
        "summary": {
            "file": summary_path(path).name,
            "sha256": new[summary_path(path).name],
        },
        "embeddings": [
            {"file": target.name, "sha256": new[target.name], **meta}
            for target, _, meta in planned
            if meta
        ],
        "removed_stale": removed,
        "unlisted_files_present": [p.name for p in unlisted],
        "note": ARTIFACTS_NOTE,
    }
    existing = _schema_version(path) if path.exists() else None
    if (path.exists() or path.is_symlink()) and (
        path.is_symlink() or existing not in REPLACEABLE_REPORT_SCHEMAS
    ):  # recheck just before replacing the report
        raise ProtectedPathError(f"refusing to overwrite {path}: not a report")
    written.append(write_json_atomic(report, path))
    if _is_journal(journal_file):
        journal_file.unlink()
    return written


def _is_journal(path: Path) -> bool:
    """Is ``path`` still a regular journal file (safe to remove)?"""
    if path.is_symlink() or not path.is_file():
        return False
    try:
        data = json.loads(read_bounded_bytes(path))
    except (OSError, ValueError):
        return False
    return (
        isinstance(data, dict) and data.get("schema_version") == JOURNAL_SCHEMA_VERSION
    )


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


def _visible(row: dict[str, Any]) -> str:
    """Never render an undetermined visibility as success."""
    value = row.get("visible_to_model")
    if value is None:
        return f"unknown ({row.get('reason', 'no reason recorded')})"
    return "yes" if value else "no (cut)"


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
                "{visible}/{not_visible}/{unknown}".format(
                    **retrieval["answer_visibility"]
                )
                if "answer_visibility" in retrieval
                else None,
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
            "Answer vis/cut/unknown",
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
                    _visible(v),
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
