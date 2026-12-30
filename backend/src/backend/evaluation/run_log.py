"""An append-only, resumable log of one evaluation run (AFT-040).

One JSON object per line, flushed to disk before the run continues. The first
line is the header: the complete configuration that identifies the run. A run
is resumed only with exactly the same configuration. An existing file is never
overwritten.

The log keeps answers, supplied context and judge replies, which human review
and resuming need. It belongs in the git-ignored ``reports/`` folder. It never
holds credentials.

Events: ``header``; ``session`` (the limits given); ``call_started`` and
``call_finished``; ``generated`` (an answer awaiting its judgment);
``attempt_failed`` (a recoverable failure: the item stays open); ``finished``
(final, never repeated); ``stopped``.

Format 2 added ``attempt_failed``, the call status ``rejected``, the charge basis
``released`` and the call's ``error``. Format 1 logs can be read and replayed, but
not resumed: they closed questions that format 2 leaves open.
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

LOG_FORMAT = "aft-040-run/2"
READABLE_FORMATS = ("aft-040-run/1", LOG_FORMAT)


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
        if log.header["format"] != LOG_FORMAT:
            raise RunLogError(
                "this log has an older format: it can be replayed, not resumed"
            )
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
            or events[0].get("format") not in READABLE_FORMATS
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

    def uncertain(self, role: str) -> set[str]:
        """Items with a ``role`` call that must not be repeated: it returned,
        failed or was cut off, and may have been billed. Only an explicit
        rejection is known to have produced nothing."""
        items: set[str] = set()
        for e in self.events:
            if e.get("role") != role:
                continue
            if e["type"] == "call_started":
                items.add(e["item"])
            elif e["type"] == "call_finished" and e["status"] == "rejected":
                items.discard(e["item"])
        return items

    def attempt_failed(self, item: str, *, stage: str, error: str, reason: str) -> None:
        """Record a recoverable failure. ``item`` stays open."""
        self.append(
            {
                "type": "attempt_failed",
                "item": item,
                "stage": stage,
                "error": error,
                "reason": reason,
                "at": now(),
            }
        )

    def failed_attempts(self) -> list[dict[str, Any]]:
        """Every recoverable failure, and whether its item finished later."""
        finished = self.items("finished")
        return [
            {
                **{k: e[k] for k in ("item", "stage", "error", "reason", "at")},
                "finished_later": e["item"] in finished,
            }
            for e in self.events
            if e["type"] == "attempt_failed"
        ]

    def ledger(self, limits: Limits) -> Ledger:
        """What all earlier sessions spent. A call that started and never
        finished keeps its reservation: it may have been billed. A rejected
        call counts as a call; only a ``released`` one costs nothing."""
        ledger = Ledger(limits)
        pending: dict[tuple[str, str], Decimal] = {}
        for e in self.events:
            if e["type"] == "call_started":
                pending[e["item"], e["role"]] = Decimal(e["reserved_usd"])
            elif e["type"] == "call_finished":
                reservation = pending.pop((e["item"], e["role"]))
                known = e["basis"] in ("reported", "released")
                ledger.record(
                    e["role"],
                    cost=Decimal(e["charged_usd"]) if known else None,
                    reservation=reservation,
                    rejected=e.get("status") == "rejected",
                )
        for (_, role), reservation in pending.items():
            ledger.record(role, cost=None, reservation=reservation)
        return ledger
