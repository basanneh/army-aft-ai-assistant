"""The blocking policy for Trivy results (AFT-026).

Blocking: critical and high vulnerabilities that have a fix, critical and high
Dockerfile mistakes, and every suspected secret. Everything else is reported.
Critical and high vulnerabilities without a fix are listed separately: they need a
risk review before any public deployment. Exceptions are always shown.

Usage: scan_report.py REPORT.json NAME. Exits with 1 if anything blocks.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from typing import Any

SERIOUS = ("CRITICAL", "HIGH")


def table(title: str, rows: list[tuple[str, ...]], header: tuple[str, ...]) -> str:
    if not rows:
        return f"**{title}:** none\n"
    lines = [f"**{title}: {len(rows)}**", "", "| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    lines += ["| " + " | ".join(row) + " |" for row in sorted(set(rows))]
    return "\n".join(lines) + "\n"


def evaluate(report: dict[str, Any], name: str) -> tuple[str, bool]:
    """The Markdown summary, and whether anything blocks."""
    blocking: list[tuple[str, ...]] = []
    unfixed: list[tuple[str, ...]] = []
    suppressed: list[tuple[str, ...]] = []
    counts: Counter[tuple[str, bool]] = Counter()
    for result in report.get("Results") or []:
        target = result["Target"]
        for found in result.get("Vulnerabilities") or []:
            fix = found.get("FixedVersion", "")
            severity = found["Severity"]
            counts[severity, bool(fix)] += 1
            package = f"{found['PkgName']} {found['InstalledVersion']}"
            row = (severity, found["VulnerabilityID"], package, fix or "no fix")
            if severity in SERIOUS:
                (blocking if fix else unfixed).append(row)
        for found in result.get("Secrets") or []:
            # The place only: never the matching text.
            place = f"{target}:{found['StartLine']}"
            blocking.append((found["Severity"], found["RuleID"], place, "secret"))
        for found in result.get("Misconfigurations") or []:
            if found["Severity"] in SERIOUS:
                blocking.append(
                    (found["Severity"], found["ID"], target, found["Title"])
                )
        for found in result.get("ExperimentalModifiedFindings") or []:
            detail = found["Finding"]
            rule = detail.get("VulnerabilityID") or detail.get("RuleID") or "?"
            suppressed.append((rule, target, found.get("Statement") or "NO REASON"))

    summary = [f"### Scan: {name}", ""]
    for fixable, label in ((True, "with a fix"), (False, "without a fix")):
        found_counts = [
            f"{severity.lower()} {counts[severity, fixable]}"
            for severity in (*SERIOUS, "MEDIUM", "LOW", "UNKNOWN")
        ]
        summary.append(f"- Vulnerabilities {label}: {', '.join(found_counts)}")
    summary += [
        "",
        table("Blocking", blocking, ("Severity", "ID", "Where", "Fix")),
        table(
            "Critical and high without a fix, for risk review",
            unfixed,
            ("Severity", "ID", "Package", "Fix"),
        ),
        table("Exceptions in use", suppressed, ("ID", "Where", "Reason")),
    ]
    return "\n".join(summary), bool(blocking)


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as file:
        summary, blocked = evaluate(json.load(file), sys.argv[2])
    print(summary)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as file:
            file.write(summary + "\n")
    if blocked:
        sys.exit(f"Scan of {sys.argv[2]}: blocking findings, see above")


if __name__ == "__main__":
    main()
