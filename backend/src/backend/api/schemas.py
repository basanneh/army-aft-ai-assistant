"""The public request, response and error contract (AFT-024).

Built field by field from ``CitedRagResult``: evidence text, prompts, scores,
embeddings and internal objects are never copied. Missing metadata stays
``null``.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field
from pydantic_core import PydanticCustomError

from backend.citations import (
    AnswerSpan,
    CitationStatus,
    CitedRagResult,
    MalformedReason,
    ResolvedCitation,
)
from backend.llm import FinishReason
from backend.rag import RagStatus
from backend.retrieval import MAX_QUERY_CHARS

MAX_QUESTION_CHARS = MAX_QUERY_CHARS
"""1,000 characters, the existing query limit. The embedding model's
512-token limit also applies and is checked by ``EmbeddingService``."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


def _check_question(value: str) -> str:
    # Checks only: the question is passed on exactly as sent.
    if not value.strip():
        raise PydanticCustomError("blank", "must not be blank")
    if "\x00" in value:
        raise PydanticCustomError("nul_character", "must not contain NUL")
    return value


class AskRequest(_Model):
    """One question. Every other setting is controlled by the server."""

    model_config = ConfigDict(
        strict=True,
        json_schema_extra={
            "examples": [{"question": "How many exercises are in CD2?"}]
        },
    )

    question: Annotated[str, AfterValidator(_check_question)] = Field(
        min_length=1,
        max_length=MAX_QUESTION_CHARS,
        description="Not blank. The embedding model's 512-token limit also applies.",
    )


class AnswerSpanOut(_Model):
    """``[start, end)`` offsets of a marker in ``answer``, counted in Unicode
    code points. JavaScript string indexes count UTF-16 code units instead."""

    start: int
    end: int


class ChunkOut(_Model):
    chunk_id: str
    chunk_set_id: int
    document_id: str
    edition_id: str


class ChapterOut(_Model):
    number: int
    title: str | None


class PageLabelOut(_Model):
    page_number: int = Field(description="Physical PDF page.")
    label: str | None = Field(description="Printed page label, or null if none.")


class SourceSpanOut(_Model):
    """Character offsets of the chunk within a page of the ingested source."""

    page_number: int
    start: int
    end: int


class CitationOut(_Model):
    """A reference to a source that was supplied to the model. It does not
    prove that the source supports the statement."""

    source_id: int = Field(description="N in `[Source N]`; valid in this response.")
    chunk: ChunkOut
    publication_number: str | None
    publication_title: str | None
    chapter: ChapterOut | None
    pages: tuple[int, ...] = Field(description="Physical PDF pages, 1-based.")
    page_labels: tuple[PageLabelOut, ...]
    source_spans: tuple[SourceSpanOut, ...]
    verification: str = Field(description="Ingestion provenance, as recorded.")
    pdf_fingerprint_verified: bool
    answer_spans: tuple[AnswerSpanOut, ...] = Field(
        description="Every occurrence of this marker, in answer order."
    )


class UnresolvedReferenceOut(_Model):
    """A well-formed marker whose number names no supplied source."""

    source_id: int
    answer_spans: tuple[AnswerSpanOut, ...]


class MalformedReferenceOut(_Model):
    reason: MalformedReason
    answer_span: AnswerSpanOut


class PromptOut(_Model):
    name: str
    version: str


class UsageOut(_Model):
    input_tokens: int
    output_tokens: int
    total_tokens: int


class TimingsOut(_Model):
    """Milliseconds. ``total_ms`` is the RAG total plus ``citation_ms``. It
    excludes request validation, response conversion and serialization, and
    other HTTP processing."""

    retrieval_ms: float
    context_assembly_ms: float
    prompt_ms: float | None
    generation_ms: float | None
    citation_ms: float
    total_ms: float


class AskResponse(_Model):
    answer: str
    rag_status: RagStatus = Field(description="What the pipeline did.")
    citation_status: CitationStatus
    finish_reason: FinishReason | None = Field(
        description="`other` means any other early stop; the cause is not known."
    )
    citations: tuple[CitationOut, ...]
    unresolved_references: tuple[UnresolvedReferenceOut, ...]
    malformed_references: tuple[MalformedReferenceOut, ...]
    prompt: PromptOut | None
    provider: str | None
    model: str | None = Field(description="As reported by the provider.")
    usage: UsageOut | None = Field(description="Null when unknown, never zero.")
    timings: TimingsOut


class HealthResponse(_Model):
    """The process is serving HTTP. Dependencies are not checked."""

    status: Literal["ok"] = "ok"


ErrorCode = Literal[
    "invalid_request",
    "not_found",
    "method_not_allowed",
    "http_error",
    "server_busy",
    "retrieval_unavailable",
    "provider_unavailable",
    "provider_timeout",
    "provider_error",
    "server_misconfigured",
    "internal_error",
]

DetailCode = Literal[
    "missing",
    "not_a_string",
    "blank",
    "too_long",
    "invalid_characters",
    "unexpected_field",
    "malformed_json",
    "other",
]


class ErrorDetail(_Model):
    field: Literal["question", "body"]
    code: DetailCode


class ErrorBody(_Model):
    code: ErrorCode
    message: str
    request_id: str
    details: tuple[ErrorDetail, ...]


class ErrorResponse(_Model):
    error: ErrorBody


def _spans(spans: tuple[AnswerSpan, ...]) -> tuple[AnswerSpanOut, ...]:
    return tuple(AnswerSpanOut(start=s.start, end=s.end) for s in spans)


def _citation(citation: ResolvedCitation) -> CitationOut:
    chapter = citation.chapter
    return CitationOut(
        source_id=citation.source_id,
        chunk=ChunkOut(
            chunk_id=citation.chunk_id,
            chunk_set_id=citation.chunk_set_id,
            document_id=citation.document_id,
            edition_id=citation.edition_id,
        ),
        publication_number=citation.publication_number,
        publication_title=citation.publication_title,
        chapter=None
        if chapter is None
        else ChapterOut(number=chapter.number, title=chapter.title),
        pages=citation.pages,
        page_labels=tuple(
            PageLabelOut(page_number=p.page_number, label=p.label)
            for p in citation.page_labels
        ),
        source_spans=tuple(
            SourceSpanOut(page_number=s.page_number, start=s.start, end=s.end)
            for s in citation.source_spans
        ),
        verification=citation.verification,
        pdf_fingerprint_verified=citation.pdf_fingerprint_verified,
        answer_spans=_spans(citation.spans),
    )


def ask_response(cited: CitedRagResult) -> AskResponse:
    """Convert the internal result to the public contract."""
    usage, prompt, timings = cited.usage, cited.prompt, cited.timings
    return AskResponse(
        answer=cited.answer,
        rag_status=cited.rag_status,
        citation_status=cited.status,
        finish_reason=cited.rag.finish_reason,
        citations=tuple(_citation(c) for c in cited.citations),
        unresolved_references=tuple(
            UnresolvedReferenceOut(source_id=u.source_id, answer_spans=_spans(u.spans))
            for u in cited.unresolved
        ),
        malformed_references=tuple(
            MalformedReferenceOut(reason=m.reason, answer_span=_spans((m.span,))[0])
            for m in cited.malformed
        ),
        prompt=None
        if prompt is None
        else PromptOut(name=prompt.name, version=prompt.version),
        provider=cited.provider,
        model=cited.model,
        usage=None
        if usage is None
        else UsageOut(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
        ),
        timings=TimingsOut(
            retrieval_ms=timings.retrieval_ms,
            context_assembly_ms=timings.assembly_ms,
            prompt_ms=timings.prompt_ms,
            generation_ms=timings.generation_ms,
            citation_ms=cited.citation_ms,
            total_ms=timings.total_ms + cited.citation_ms,
        ),
    )
