"""Exceptions to sanitized HTTP errors, in one table (AFT-024).

The most specific class in an exception's MRO that has an entry decides the
status and code. Clients get the fixed message for that code, never the
exception's own text. Technical failures only: RAG and citation outcomes are
statuses in a 200 response.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from backend.api.observability import RequestRecord, request_record
from backend.api.runtime import ServerBusyError
from backend.api.schemas import (
    DetailCode,
    ErrorBody,
    ErrorCode,
    ErrorDetail,
    ErrorResponse,
)
from backend.database import DatabaseConfigError, DatabaseConnectionError
from backend.embeddings import (
    EmbeddingConfigError,
    EmbeddingInputError,
    InputTooLongError,
)
from backend.llm import (
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from backend.retrieval import (
    InvalidRetrievalRequestError,
    RetrievalDatabaseError,
    RetrievalError,
)

BUSY_RETRY_AFTER_SECONDS = 1


@dataclass(frozen=True, slots=True)
class ErrorSpec:
    status: int
    code: ErrorCode


INTERNAL = ErrorSpec(500, "internal_error")
_MISCONFIGURED = ErrorSpec(500, "server_misconfigured")

ERROR_MAP: Mapping[type[Exception], ErrorSpec] = MappingProxyType(
    {
        # The question is the only text embedded during a request.
        EmbeddingInputError: ErrorSpec(422, "invalid_request"),
        InputTooLongError: ErrorSpec(422, "invalid_request"),
        # Temporary infrastructure failures.
        ServerBusyError: ErrorSpec(503, "server_busy"),
        DatabaseConnectionError: ErrorSpec(503, "retrieval_unavailable"),
        RetrievalDatabaseError: ErrorSpec(503, "retrieval_unavailable"),
        ProviderUnavailableError: ErrorSpec(503, "provider_unavailable"),
        ProviderRateLimitError: ErrorSpec(503, "provider_unavailable"),
        ProviderTimeoutError: ErrorSpec(504, "provider_timeout"),
        ProviderResponseError: ErrorSpec(502, "provider_error"),
        ProviderError: ErrorSpec(502, "provider_error"),
        # The operator must act; retrying or logging in would not help.
        ProviderAuthenticationError: _MISCONFIGURED,
        ProviderConfigurationError: _MISCONFIGURED,
        DatabaseConfigError: _MISCONFIGURED,
        EmbeddingConfigError: _MISCONFIGURED,
        # Missing, incompatible or incomplete collection; outdated schema.
        RetrievalError: _MISCONFIGURED,
        # Requests this server built. The question was already validated.
        InvalidRetrievalRequestError: INTERNAL,
        ProviderRequestError: INTERNAL,
    }
)
"""Everything else (context, prompt, RAG, citation and unforeseen errors) is
:data:`INTERNAL`."""

MESSAGES: Mapping[ErrorCode, str] = MappingProxyType(
    {
        "invalid_request": "The request is invalid.",
        "not_found": "The requested resource does not exist.",
        "method_not_allowed": "The method is not allowed for this resource.",
        "http_error": "The request could not be processed.",
        "server_busy": "The server is handling its maximum number of requests.",
        "retrieval_unavailable": "The document store is temporarily unavailable.",
        "provider_unavailable": "The language model is temporarily unavailable.",
        "provider_timeout": "The language model did not respond in time.",
        "provider_error": "The language model returned an unusable response.",
        "server_misconfigured": "The server is not configured correctly.",
        "internal_error": "An unexpected error occurred.",
    }
)

_DETAIL_CODES: Mapping[str, DetailCode] = MappingProxyType(
    {
        "missing": "missing",
        "string_type": "not_a_string",
        "string_too_short": "blank",
        "string_too_long": "too_long",
        "string_unicode": "invalid_characters",
        "nul_character": "invalid_characters",
        "blank": "blank",
        "extra_forbidden": "unexpected_field",
        "json_invalid": "malformed_json",
    }
)


def classify(exc: BaseException) -> ErrorSpec:
    for cls in type(exc).__mro__:
        spec = ERROR_MAP.get(cls)
        if spec is not None:
            return spec
    return INTERNAL


def _respond(
    record: RequestRecord,
    spec: ErrorSpec,
    details: Iterable[ErrorDetail] = (),
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorBody(
            code=spec.code,
            message=MESSAGES[spec.code],
            request_id=record.request_id,
            details=tuple(details),
        )
    )
    return JSONResponse(
        body.model_dump(mode="json"), spec.status, headers=dict(headers or {})
    )


def exception_response(record: RequestRecord, exc: Exception) -> JSONResponse:
    """The sanitized response for any non-HTTP exception."""
    spec = classify(exc)
    record.record_error(spec.code, exc)
    details: tuple[ErrorDetail, ...] = ()
    if isinstance(exc, EmbeddingInputError):
        code: DetailCode = "too_long" if isinstance(exc, InputTooLongError) else "other"
        details = (ErrorDetail(field="question", code=code),)
    headers = (
        {"Retry-After": str(BUSY_RETRY_AFTER_SECONDS)}
        if isinstance(exc, ServerBusyError)
        else None
    )
    return _respond(record, spec, details, headers)


def _validation_details(errors: Iterable[Mapping[str, Any]]) -> list[ErrorDetail]:
    """Fixed codes only. An unexpected field's name is client text, so it is
    reported against the body, and repeats are collapsed."""
    details: dict[ErrorDetail, None] = {}
    for error in errors:
        code = _DETAIL_CODES.get(error["type"], "other")
        on_question = (
            tuple(error["loc"])[:2] == ("body", "question")
            and code != "unexpected_field"
        )
        details[ErrorDetail(field="question" if on_question else "body", code=code)] = (
            None
        )
    return list(details)


async def _on_mapped(request: Request, exc: Exception) -> JSONResponse:
    return exception_response(request_record(request.scope), exc)


async def _on_validation(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    record = request_record(request.scope)
    record.record_error("invalid_request")
    spec = ErrorSpec(422, "invalid_request")
    return _respond(record, spec, _validation_details(exc.errors()))


async def _on_http(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, HTTPException)
    details: tuple[ErrorDetail, ...] = ()
    if exc.status_code == 400:
        # FastAPI's answer to a body it cannot decode (for example invalid
        # UTF-8). Reported like any other malformed JSON.
        spec = ErrorSpec(422, "invalid_request")
        details = (ErrorDetail(field="body", code="malformed_json"),)
    elif exc.status_code == 404:
        spec = ErrorSpec(404, "not_found")
    elif exc.status_code == 405:
        spec = ErrorSpec(405, "method_not_allowed")
    else:
        spec = ErrorSpec(exc.status_code, "http_error")
    record = request_record(request.scope)
    record.record_error(spec.code)
    return _respond(record, spec, details, exc.headers)


def register_exception_handlers(app: FastAPI) -> None:
    """Exceptions without an entry reach ``RequestMiddleware`` instead."""
    app.add_exception_handler(RequestValidationError, _on_validation)
    app.add_exception_handler(HTTPException, _on_http)
    for exception_type in ERROR_MAP:
        app.add_exception_handler(exception_type, _on_mapped)


def _documented(description: str, *codes: ErrorCode) -> dict[str, Any]:
    return {
        "model": ErrorResponse,
        "description": description,
        "content": {
            "application/json": {
                "examples": {
                    code: {
                        "value": {
                            "error": {
                                "code": code,
                                "message": MESSAGES[code],
                                "request_id": "0" * 32,
                                "details": [{"field": "question", "code": "blank"}]
                                if code == "invalid_request"
                                else [],
                            }
                        }
                    }
                    for code in codes
                }
            }
        },
    }


ASK_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    422: _documented("The request or question is invalid.", "invalid_request"),
    500: _documented(
        "Server configuration or internal failure.",
        "server_misconfigured",
        "internal_error",
    ),
    502: _documented("Unusable language model response.", "provider_error"),
    503: _documented(
        "Temporarily unavailable. `server_busy` includes `Retry-After`.",
        "server_busy",
        "retrieval_unavailable",
        "provider_unavailable",
    ),
    504: _documented("Language model timeout.", "provider_timeout"),
}
