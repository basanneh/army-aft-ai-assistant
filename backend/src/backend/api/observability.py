"""Content-free request logging and the outermost error boundary (AFT-024).

One structured record per HTTP request, built only from server-controlled
values: fixed codes, statuses, counts, timings and a server-generated request
ID. Questions, answers, evidence, prompts, URLs, header values, exception
messages and provider or model names are never logged.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
_SCOPE_KEY = "backend.api.request"
_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})

_LOG_FIELDS = (
    # This module's request record.
    "request_id",
    "method",
    "route",
    "http_status",
    "duration_ms",
    "error_code",
    "error_type",
    "error_location",
    "rag_status",
    "citation_status",
    "citations",
    "unresolved_references",
    "malformed_references",
    "retrieval_ms",
    "context_assembly_ms",
    "prompt_ms",
    "generation_ms",
    "citation_ms",
    "total_ms",
    # ClaudeProvider's records (AFT-019); its fixed provider ID is left out.
    "error_category",
    "latency_ms",
    "input_tokens",
    "output_tokens",
    "finish_reason",
)


@dataclass(slots=True)
class RequestRecord:
    """Facts collected about one request for its log line."""

    request_id: str
    fields: dict[str, Any] = field(default_factory=dict)

    def record_error(self, code: str, exc: BaseException | None = None) -> None:
        self.fields["error_code"] = code
        if exc is not None:
            self.fields["error_type"] = type(exc).__name__
            self.fields["error_location"] = _location(exc)


def request_record(scope: Scope) -> RequestRecord:
    return scope[_SCOPE_KEY]


def _location(exc: BaseException) -> str | None:
    """``module:line`` of the innermost frame in this application."""
    found = None
    trace = exc.__traceback__
    while trace is not None:
        module = trace.tb_frame.f_globals.get("__name__", "")
        if module.startswith("backend."):
            found = f"{module}:{trace.tb_lineno}"
        trace = trace.tb_next
    return found


class RequestMiddleware:
    """Assigns a request ID, logs one record, and answers unexpected errors.

    Starlette re-raises an unhandled exception after responding, and Uvicorn
    then logs its message and traceback. Both could hold request content, so
    unexpected exceptions stop here: the client gets the sanitized 500 and the
    log gets the exception's type and code location.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        # Imported here: errors.py uses this module's RequestRecord.
        from backend.api.errors import exception_response

        # A client-supplied ID is ignored: it would be untrusted log content.
        record = RequestRecord(uuid.uuid4().hex)
        scope[_SCOPE_KEY] = record
        started = time.perf_counter()
        status: int | None = None

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = record.request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception as exc:
            response = exception_response(record, exc)
            if status is None:
                await response(scope, receive, send_with_id)
        finally:
            method = scope["method"]
            logger.info(
                "api request",
                extra={
                    "request_id": record.request_id,
                    "method": method if method in _METHODS else "other",
                    # The route template, never the requested path or query.
                    "route": getattr(scope.get("route"), "path", None),
                    "http_status": status,
                    "duration_ms": (time.perf_counter() - started) * 1000.0,
                    **record.fields,
                },
            )


class JsonFormatter(logging.Formatter):
    """One JSON object per record: standard fields plus an allowlist of extras.

    Unlisted extras are dropped, and an attached exception is reduced to its
    type name.
    """

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for name in _LOG_FIELDS:
            value = getattr(record, name, None)
            if value is not None:
                entry[name] = round(value, 3) if isinstance(value, float) else value
        if record.exc_info and record.exc_info[0] is not None:
            entry["exception_type"] = record.exc_info[0].__name__
        return json.dumps(entry)


def configure_logging() -> None:
    """Send the application's INFO records to stderr as JSON. Idempotent.

    Uvicorn configures only its own loggers, so without a handler these
    records would be discarded.
    """
    app_logger = logging.getLogger("backend")
    if not any(isinstance(h.formatter, JsonFormatter) for h in app_logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        app_logger.addHandler(handler)
    app_logger.setLevel(logging.INFO)


def protect_sdk_logs() -> None:
    """Raise the Anthropic SDK and its HTTP loggers to INFO.

    At DEBUG the SDK logs whole request bodies, prompts included, and
    ``ANTHROPIC_LOG=debug`` turns that on.
    """
    roots = ("anthropic", "httpx2", "httpcore2")
    existing = [
        name
        for name in logging.Logger.manager.loggerDict
        if name.startswith(tuple(f"{root}." for root in roots))
    ]
    for name in roots:
        sdk_logger = logging.getLogger(name)
        if sdk_logger.getEffectiveLevel() < logging.INFO:
            sdk_logger.setLevel(logging.INFO)
    for name in existing:
        child = logging.getLogger(name)
        if child.getEffectiveLevel() < logging.INFO:
            child.setLevel(logging.INFO)
