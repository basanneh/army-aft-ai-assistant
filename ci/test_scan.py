"""Regression tests for the secret scan and its public report (AFT-026).

The credentials are synthetic and random. They are made here, written to a temporary
folder and deleted, so none is ever in the repository.

Usage: python3 ci/test_scan.py
"""

from __future__ import annotations

import json
import os
import secrets
import string
import subprocess
import sys
import tempfile
from pathlib import Path

CI = Path(__file__).resolve().parent
SDK = "app/.venv/lib/python3.12/site-packages/anthropic"

problems: list[str] = []


def check(name: str, ok: bool) -> None:
    print(("ok  " if ok else "FAIL ") + name)
    if not ok:
        problems.append(name)


def token(prefix: str, alphabet: str, length: int) -> str:
    return prefix + "".join(secrets.choice(alphabet) for _ in range(length))


def aws_key() -> str:
    return token("AKIA", string.ascii_uppercase + "234567", 16)


def github_token() -> str:
    return token("ghp_", string.ascii_letters + string.digits, 36)


def run(command: list[str], folder: Path) -> tuple[int, str]:
    """The exit code and everything printed or added to the job summary."""
    summary = folder / "summary.md"
    summary.unlink(missing_ok=True)
    env = {
        **os.environ,
        "AFT_CI_REPORTS": str(folder / "reports"),
        "GITHUB_STEP_SUMMARY": str(summary),
    }
    done = subprocess.run(command, env=env, capture_output=True, text=True)
    text = done.stdout + done.stderr
    return done.returncode, text + (summary.read_text() if summary.exists() else "")


def leaked(values: list[str], text: str) -> bool:
    """Any eight neighbouring characters of a value count, not just all of it."""
    return any(v[i : i + 8] in text for v in values for i in range(len(v) - 7))


def scan_finds_credentials(folder: Path) -> None:
    places = {
        "src/app.py": aws_key(),
        "backend/tests/test_login.py": github_token(),
        "README.md": aws_key(),
        "docs/guide.md": github_token(),
        "deploy-test.yaml": aws_key(),
        "settings_test.txt": github_token(),
        "examples/example.env": aws_key(),
        "vendor/library/config.py": github_token(),
        "frontend/package-lock.json": aws_key(),
        # Exceptions name files, so a neighbour of an exempt file is still scanned.
        f"{SDK}/types/beta/other.py": github_token(),
    }
    # A file named after its secret must not reveal it either.
    named = github_token()
    tree = folder / "tree"
    for place, value in places.items():
        (tree / place).parent.mkdir(parents=True, exist_ok=True)
        (tree / place).write_text(f'some text\nvalue = "{value}"\n')
    (tree / f"{named}.txt").write_text(f'value = "{named}"\n')

    status, printed = run([str(CI / "scan.sh"), "directory", str(tree)], folder)
    check("a scan with credentials fails", status == 1)
    reports = sorted(p.name for p in (folder / "reports").rglob("*"))
    check("only the public report is left", reports == ["directory.json"])
    public = (folder / "reports/directory.json").read_text()
    blocking = json.loads(public)["blocking"]
    found = {(f["location"], f.get("line"), f["type"]) for f in blocking}
    for place in places:
        check(f"found in {place}, with its line", (place, 2, "secret") in found)
    check(
        "the rule is named",
        {"aws-access-key-id", "github-pat"} <= {f["id"] for f in blocking},
    )
    check("an unusual file name is hidden", len(blocking) == len(places) + 1)
    values = [*places.values(), named]
    check("no credential in the public report", not leaked(values, public))
    check("no credential in the log or summary", not leaked(values, printed))


def report_copies_nothing_else(folder: Path) -> None:
    value = github_token()
    text = {"Match": value, "Title": value, "Code": {"Lines": [{"Content": value}]}}
    secret = {"RuleID": "github-pat", "Severity": "CRITICAL", "StartLine": 7, **text}
    package = {
        "VulnerabilityID": "CVE-2027-0001",
        "Severity": "HIGH",
        "PkgName": "demo",
        "InstalledVersion": "1.0",
        "Description": value,
    }
    raw = {
        "SchemaVersion": 2,
        "Metadata": {"ImageConfig": {"history": value, "config": {"Env": [value]}}},
        "Results": [
            {
                "Target": "app/file.py",
                "Vulnerabilities": [package, {**package, "FixedVersion": "1.1"}],
                "ExperimentalModifiedFindings": [
                    {
                        "Type": "secret",
                        "Statement": value,
                        "Source": value,
                        "Finding": secret,
                    }
                ],
            }
        ],
    }
    raw_path, public_path = folder / "raw.json", folder / "public.json"
    command = [
        sys.executable,
        str(CI / "scan_report.py"),
        str(raw_path),
        str(public_path),
        "x",
    ]

    raw_path.write_text(json.dumps(raw))
    status, printed = run(command, folder)
    public = json.loads(public_path.read_text())
    check(
        "a vulnerability with a fix blocks",
        status == 1 and len(public["blocking"]) == 1,
    )
    check(
        "one without a fix is reported",
        [f["id"] for f in public["other"]] == ["CVE-2027-0001"],
    )
    exception = {"type", "id", "severity", "location", "line"}
    check(
        "an exception keeps its metadata",
        [set(e) for e in public["exceptions"]] == [exception],
    )
    check("no text of an exception", not leaked([value], json.dumps(public) + printed))

    broken = {
        "a secret where the rule belongs": {
            "Secrets": [{**secret, "RuleID": f"{value} "}]
        },
        "an unknown severity": {"Secrets": [{**secret, "Severity": value}]},
        "a missing line": {
            "Secrets": [{"RuleID": "x", "Severity": "HIGH", "Match": value}]
        },
        "an unknown exception": {
            "ExperimentalModifiedFindings": [{"Type": value, "Finding": secret}]
        },
        "a wrong structure": {"Secrets": [value]},
    }
    for name, result in broken.items():
        public_path.unlink(missing_ok=True)
        report = {"SchemaVersion": 2, "Results": [{"Target": "app/file.py", **result}]}
        raw_path.write_text(json.dumps(report))
        status, printed = run(command, folder)
        safe = status != 0 and not public_path.exists() and not leaked([value], printed)
        check(f"{name}: fails, writes and shows nothing", safe)
    raw_path.write_text(value)
    status, printed = run(command, folder)
    check(
        "invalid JSON fails and shows nothing",
        status != 0 and not leaked([value], printed),
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as name:
        scan_finds_credentials(Path(name))
    with tempfile.TemporaryDirectory() as name:
        report_copies_nothing_else(Path(name))
    if problems:
        sys.exit(f"{len(problems)} checks failed")


if __name__ == "__main__":
    main()
