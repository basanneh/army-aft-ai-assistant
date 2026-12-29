"""The versioned HTTP endpoints (AFT-024)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from backend.api.errors import ASK_ERROR_RESPONSES
from backend.api.observability import request_record
from backend.api.runtime import ApiRuntime
from backend.api.schemas import AskRequest, AskResponse, HealthResponse, ask_response
from backend.citations import resolve_citations

router = APIRouter(prefix="/api/v1")


async def get_runtime(request: Request) -> ApiRuntime:
    """The runtime the lifespan created. Tests can override this dependency."""
    return request.app.state.runtime


@router.get("/health", summary="Liveness check")
async def health() -> HealthResponse:
    """The process is serving HTTP. The model, database and language model are
    not checked."""
    return HealthResponse()


@router.post(
    "/ask",
    summary="Answer a question from the indexed publication, with citations",
    responses=ASK_ERROR_RESPONSES,
)
def ask(
    body: AskRequest,
    request: Request,
    runtime: Annotated[ApiRuntime, Depends(get_runtime)],
) -> AskResponse:
    """A 200 response means the pipeline completed. Read `rag_status` and
    `citation_status` for the outcome: `context_budget_exhausted` is a
    configuration problem, not an answer or an abstention, and no status
    asserts that an answer is correct."""
    # Synchronous on purpose: FastAPI runs it in a worker thread, so blocking
    # inference, database and provider calls do not stop the event loop.
    settings = runtime.settings
    with runtime.limiter.permit():
        rag = runtime.service.answer(
            settings.retrieval_request(body.question), settings.rag_options()
        )
        cited = resolve_citations(rag)
    response = ask_response(cited)

    usage, timings = response.usage, response.timings
    request_record(request.scope).fields.update(
        rag_status=response.rag_status,
        citation_status=response.citation_status,
        finish_reason=response.finish_reason,
        citations=len(response.citations),
        unresolved_references=len(response.unresolved_references),
        malformed_references=len(response.malformed_references),
        input_tokens=None if usage is None else usage.input_tokens,
        output_tokens=None if usage is None else usage.output_tokens,
        **timings.model_dump(),
    )
    return response
