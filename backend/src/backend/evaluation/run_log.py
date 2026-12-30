"""An append-only, resumable log of one evaluation run (AFT-040).

One JSON object per line, flushed to disk before the run continues. The first
line is the header: the complete configuration that identifies the run. A run
is resumed only with exactly the same configuration. An existing file is never
overwritten.

The log keeps answers, supplied context and judge replies, which human review
and resuming need. It belongs in the git-ignored ``reports/`` folder. It never
holds credentials.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from backend.evaluation.budget import Ledger, Limits

LOG_FORMAT = "aft-040-run/1"


class RunLogError(RuntimeError):
    """The run log is unusable or belongs to a different configuration."""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def config_sha256(config: Mapping[str, Any]) -> str:
    text = json.dumps(config, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


class RunLog:
    def __init__(self, path: Path, events: list[dict[str, Any]]) -> None:
        self.path = path
        self.events = events

    @property
    def header(self) -> dict[str, Any]:
        return self.events[0]

    @property
    def config(self) -> dict[str, Any]:
        return self.header["config"]

    @classmethod
    def create(cls, path: Path, *, kind: str, config: Mapping[str, Any]) -> RunLog:
        """Start a run. Raises ``FileExistsError`` rather than overwrite."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8"):
            pass
        log = cls(path, [])
        log.append(
            {
                "type": "header",
                "format": LOG_FORMAT,
                "kind": kind,
                "created_at": now(),
                "config_sha256": config_sha256(config),
                "config": dict(config),
            }
        )
        return log

    @classmethod
    def resume(cls, path: Path, *, kind: str, config: Mapping[str, Any]) -> RunLog:
        """Reopen a run whose configuration is identical to ``config``."""
        log = cls.load(path)
        if log.header["kind"] != kind:
            raise RunLogError(f"this log is a {log.header['kind']} run, not {kind}")
        # Compared as JSON, exactly as it was stored.
        current = json.loads(json.dumps(config, ensure_ascii=False))
        if log.config != current:
            changed = sorted(
                k
                for k in {*log.config, *current}
                if log.config.get(k) != current.get(k)
            )
            raise RunLogError(
                "the configuration changed since this run started "
                f"({', '.join(changed)}); start a new run instead"
            )
        return log

    @classmethod
    def load(cls, path: Path) -> RunLog:
        """Read a log. A last line cut off by a crash is removed: its event
        never completed, and the call it may describe stays marked as started."""
        raw = path.read_bytes()
        complete = raw[: raw.rfind(b"\n") + 1]
        events = []
        for number, line in enumerate(complete.splitlines(), start=1):
            try:
                event = json.loads(line)
            except ValueError:
                event = None
            if not isinstance(event, dict) or "type" not in event:
                raise RunLogError(f"line {number} of the run log is damaged")
            events.append(event)
        if (
            not events
            or events[0].get("format") != LOG_FORMAT
            or events[0].get("config_sha256") != config_sha256(events[0]["config"])
        ):
            raise RunLogError("not a readable AFT-040 run log")
        if len(complete) != len(raw):
            with path.open("r+b") as file:
                file.truncate(len(complete))
        return cls(path, events)

    def append(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"
        with self.path.open("a", encoding="utf-8") as file:
            file.write(line)
            file.flush()
            os.fsync(file.fileno())
        self.events.append(json.loads(line))

    # ------------------------------------------------------------- state

    def items(self, event_type: str) -> dict[str, dict[str, Any]]:
        """item -> ``record`` of its ``generated`` or ``finished`` event."""
        return {e["item"]: e["record"] for e in self.events if e["type"] == event_type}

    def started(self, role: str) -> set[str]:
        """Items whose ``role`` call was started, whether or not it ended."""
        return {
            e["item"]
            for e in self.events
            if e["type"] == "call_started" and e["role"] == role
        }

    def ledger(self, limits: Limits) -> Ledger:
        """What all earlier sessions spent. A call that started and never
        finished keeps its reservation: it may have been billed."""
        ledger = Ledger(limits)
        pending: dict[tuple[str, str], Decimal] = {}
        for e in self.events:
            if e["type"] == "call_started":
                pending[e["item"], e["role"]] = Decimal(e["reserved_usd"])
            elif e["type"] == "call_finished":
                reservation = pending.pop((e["item"], e["role"]))
                known = e["basis"] == "reported"
                ledger.record(
                    e["role"],
                    cost=Decimal(e["charged_usd"]) if known else None,
                    reservation=reservation,
                )
        for (_, role), reservation in pending.items():
            ledger.record(role, cost=None, reservation=reservation)
        return ledger
