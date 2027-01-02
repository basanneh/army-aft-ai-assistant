"""The blocking policy and the public report for Trivy results (AFT-026).

Blocking: critical and high vulnerabilities that have a fix, critical and high
Dockerfile mistakes, and every suspected secret. Everything else is reported.
Critical and high vulnerabilities without a fix are listed separately: they need a
risk review before any public deployment. Exceptions are always shown.

Trivy's report can contain the text around a secret. The public report is therefore
built from the fields named here, and nothing is copied by default. A value that does
not look as expected stops the program before anything is written or printed.

Usage: scan_report.py RAW.json PUBLIC.json NAME
Exits with 1 if anything blocks or if the report cannot be made.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SEVERITIES = ("CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN")
SERIOUS = SEVERITIES[:2]

Finding = dict[str, str | int]

# One line without spaces or quotes. Secrets could fit, so these patterns are only
# applied to fields that Trivy fills from its own rules and package databases.
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
PACKAGE = re.compile(r"[A-Za-z0-9@][A-Za-z0-9@/._+:~-]{0,199}")
VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9 .,_+:~<>=|!^*()-]{0,299}")
# Chosen by whoever adds a file, so a name that looks unusual is not repeated.
LOCATION = re.compile(r"[A-Za-z0-9@/._+ ()-]{1,300}")
HIDDEN_LOCATION = "(unusual file name, hidden)"
LONG_TOKEN = re.compile(r"[A-Za-z0-9+]{32,}")


class ReportError(Exception):
    """The raw report is not as expected. The message never contains its values."""


def field(source: dict[str, Any], name: str, pattern: re.Pattern[str]) -> str:
    value = source.get(name)
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ReportError(f"field {name} is missing or has an unexpected form")
    return value


def severity(source: dict[str, Any]) -> str:
    value = source.get("Severity")
    if value not in SEVERITIES:
        raise ReportError("field Severity has an unexpected value")
    return value


def location(target: Any) -> str:
    if not isinstance(target, str):
        raise ReportError("field Target is missing")
    # A file could be named after the secret that it contains.
    if not LOCATION.fullmatch(target) or LONG_TOKEN.search(target):
        return HIDDEN_LOCATION
    return target


def line(source: dict[str, Any]) -> int:
    value = source.get("StartLine")
    if type(value) is not int:
        raise ReportError("field StartLine is missing")
    return value


def vulnerability(source: dict[str, Any], target: str) -> Finding:
    found: Finding = {
        "type": "vulnerability",
        "id": field(source, "VulnerabilityID", ID),
        "severity": severity(source),
        "location": target,
        "package": field(source, "PkgName", PACKAGE),
        "installed": field(source, "InstalledVersion", VERSION),
    }
    if source.get("FixedVersion"):
        found["fixed"] = field(source, "FixedVersion", VERSION)
    return found


def secret(source: dict[str, Any], target: str) -> Finding:
    return {
        "type": "secret",
        "id": field(source, "RuleID", ID),
        "severity": severity(source),
        "location": target,
        "line": line(source),
    }


def misconfiguration(source: dict[str, Any], target: str) -> Finding:
    return {
        "type": "misconfiguration",
        "id": field(source, "ID", ID),
        "severity": severity(source),
        "location": target,
    }


KINDS = {
    "Vulnerabilities": vulnerability,
    "Secrets": secret,
    "Misconfigurations": misconfiguration,
}
SUPPRESSED_KINDS = {
    "vulnerability": vulnerability,
    "secret": secret,
    "misconfiguration": misconfiguration,
}


def blocks(found: Finding) -> bool:
    if found["type"] == "secret":
        return True
    if found["severity"] not in SERIOUS:
        return False
    return found["type"] == "misconfiguration" or "fixed" in found


def sanitize(raw: Any, name: str) -> dict[str, Any]:
    """The public report: only fields that are named in this file."""
    if not isinstance(raw, dict) or raw.get("SchemaVersion") != 2:
        raise ReportError("this is not a Trivy report of schema version 2")
    findings: list[Finding] = []
    exceptions: list[Finding] = []
    for result in raw.get("Results") or []:
        target = location(result.get("Target"))
        for key, convert in KINDS.items():
            findings += [convert(found, target) for found in result.get(key) or []]
        for entry in result.get("ExperimentalModifiedFindings") or []:
            convert = SUPPRESSED_KINDS.get(entry.get("Type"))
            if convert is None:
                raise ReportError("an exception has an unexpected type")
            # The reason is in ci/trivyignore.yaml and is not repeated.
            exceptions.append(convert(entry["Finding"], target))
    return {
        "scan": name,
        "blocking": [f for f in findings if blocks(f)],
        "other": [f for f in findings if not blocks(f)],
        "exceptions": exceptions,
    }


def table(title: str, findings: list[Finding]) -> str:
    if not findings:
        return f"**{title}:** none\n"
    rows = Counter(
        (
            str(f["severity"]),
            str(f["id"]),
            f"{f['package']} {f['installed']}"
            if "package" in f
            else f"{f['location']}:{f.get('line', 1)}",
            str(f.get("fixed", "no fix" if "package" in f else "–")),
        )
        for f in findings
    )
    lines = [f"**{title}: {len(findings)}**", "", "| Severity | ID | Where | Fix |"]
    lines.append("| --- | --- | --- | --- |")
    for row in sorted(rows, key=lambda r: (SEVERITIES.index(r[0]), *r[1:])):
        # A vertical bar would start a new column.
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |")
    return "\n".join(lines) + "\n"


def summarize(report: dict[str, Any]) -> str:
    """Markdown, made from the sanitized report only."""
    everything = [*report["blocking"], *report["other"]]
    lines = [f"### Scan: {report['scan']}", ""]
    for fixable, label in ((True, "with a fix"), (False, "without a fix")):
        counts = Counter(
            f["severity"]
            for f in everything
            if f["type"] == "vulnerability" and ("fixed" in f) is fixable
        )
        shown = ", ".join(f"{s.lower()} {counts[s]}" for s in SEVERITIES)
        lines.append(f"- Vulnerabilities {label}: {shown}")
    unfixed = [f for f in report["other"] if f["severity"] in SERIOUS]
    lines += [
        "",
        table("Blocking", report["blocking"]),
        table("Critical and high without a fix, for risk review", unfixed),
        table("Exceptions in use, see ci/trivyignore.yaml", report["exceptions"]),
    ]
    return "\n".join(lines)


def main() -> None:
    raw_path, public_path, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    try:
        report = sanitize(json.loads(raw_path.read_text(encoding="utf-8")), name)
        summary = summarize(report)
    except ReportError as error:
        sys.exit(f"Scan of {name}: no report was made: {error}")
    except Exception as error:
        # Only the type: a message or traceback could show the raw report.
        sys.exit(f"Scan of {name}: no report was made: {type(error).__name__}")
    public_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(summary)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as file:
            file.write(summary + "\n")
    if report["blocking"]:
        sys.exit(f"Scan of {name}: blocking findings, see above")


if __name__ == "__main__":
    main()
