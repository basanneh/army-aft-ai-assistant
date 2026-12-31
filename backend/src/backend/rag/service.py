"""The grounded RAG orchestration service (AFT-022).

:class:`RagService` coordinates existing components and reimplements none:

1. Resolve the ``grounded_answer`` prompt version in the injected registry
   (an unknown explicit version fails before any retrieval).
2. Retrieval through the injected retriever: semantic (the default) or hybrid,
   as the type of the request says. No connection is
   passed, so the retriever opens, uses and closes its own connection: the
   database work is finished before generation starts.
3. Check the response against the request (type, chunk set, embedding
   space, ``top_k`` and filters).
4. AFT-021 :func:`~backend.context.assemble_context`.
5. No generation when the context is empty: ``insufficient_evidence`` when
   retrieval returned no chunks, ``context_budget_exhausted`` when chunks were
   retrieved but none fit the budget. No prompt, no provider call.
6. AFT-020 :func:`~backend.prompts.build_generation_request` with the raw
   context and the version resolved in step 1, from the same registry.
7. One call to the injected :class:`~backend.llm.LLMProvider`.
8. A validated, immutable :class:`~backend.rag.RagResult`.

Errors from retrieval, context assembly, prompts and providers propagate with
their own types. There is no catch-all, retry, provider fallback or
fabricated answer. Questions, evidence, prompts, answers and
provider-supplied identifiers are untrusted data and are never logged.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Protocol

from backend.context import InvalidRetrievalInputError, assemble_context
from backend.llm import GenerationResponse, LLMProvider, ProviderResponseError
from backend.prompts import (
    DEFAULT_PROMPT_REGISTRY,
    GROUNDED_ANSWER,
    PromptRegistry,
    build_generation_request,
)
from backend.rag.models import (
    CONTEXT_BUDGET_EXHAUSTED_ANSWER,
    INSUFFICIENT_EVIDENCE_ANSWER,
    RagOptions,
    RagResult,
    RagTimings,
    classify,
)
from backend.retrieval import (
    HybridChunk,
    HybridRequest,
    HybridResponse,
    IncompatibleEmbeddingSpaceError,
    RetrievalCollection,
    RetrievalRequest,
    RetrievalResponse,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)

_PROMPT_VERSION = re.compile(r"[0-9]{1,6}\.[0-9]{1,6}\.[0-9]{1,6}")
"""Only a numeric MAJOR.MINOR.PATCH prompt version is logged (PromptTemplate
already enforces this format). Provider and model strings come from outside
the application and are never logged: a string can be free of control
characters and still be confidential. They stay in the result."""


class Retriever(Protocol):
    """What the service needs from a retriever. ``SemanticRetriever`` answers a
    ``RetrievalRequest``, ``HybridRetriever`` a ``HybridRequest``; the service
    never passes a connection."""

    def search(self, request: Any) -> RetrievalResponse | HybridResponse: ...


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def check_response(request: RetrievalRequest | HybridRequest, response: object) -> None:
    """Check that a retrieval response answers *this* request.

    The response does not record the query, so the checks cover what it
    does expose: the collection identity, the embedding space, the result
    count and the chapter and content-class filters. Citation metadata and
    provenance are checked again by the context assembler.

    Raises:
        IncompatibleEmbeddingSpaceError: A different embedding space.
        InvalidRetrievalInputError: Anything else that does not match.
    """
    expected = (
        HybridResponse if isinstance(request, HybridRequest) else RetrievalResponse
    )
    if not isinstance(response, expected):
        raise InvalidRetrievalInputError(
            f"the retriever must return a {expected.__name__} for this request"
        )
    if not isinstance(response.collection, RetrievalCollection):
        raise InvalidRetrievalInputError("response collection metadata is malformed")
    if response.collection.space_fingerprint != request.space_fingerprint:
        raise IncompatibleEmbeddingSpaceError(
            "the retrieval response belongs to a different embedding space "
            "than the request"
        )
    if response.collection.chunk_set_id != request.chunk_set_id:
        raise InvalidRetrievalInputError(
            "the retrieval response is for a different chunk set than the request"
        )
    if not isinstance(response.results, tuple):
        raise InvalidRetrievalInputError("response results must be a tuple")
    if len(response.results) > request.top_k:
        raise InvalidRetrievalInputError(
            "the retrieval response has more results than the request's top_k"
        )
    for position, result in enumerate(response.results, start=1):
        if isinstance(result, HybridChunk):
            result = result.source
        elif not isinstance(result, RetrievedChunk):
            continue  # rejected with its position by the context assembler
        if request.chapter is not None and (
            getattr(result.chapter, "number", None) != request.chapter
        ):
            raise InvalidRetrievalInputError(
                f"result {position} does not match the requested chapter"
            )
        if request.content_class is not None and (
            result.content_class != request.content_class
        ):
            raise InvalidRetrievalInputError(
                f"result {position} does not match the requested content class"
            )


class RagService:
    """Answers one question from one explicitly selected collection.

    The retriever, provider and prompt registry are injected; nothing is
    chosen automatically. A semantic request accepts only a semantic response
    and a hybrid request only a hybrid one; lexical and reranked responses are
    always rejected.
    """

    def __init__(
        self,
        retriever: Retriever,
        provider: LLMProvider,
        *,
        registry: PromptRegistry = DEFAULT_PROMPT_REGISTRY,
    ) -> None:
        if not callable(getattr(retriever, "search", None)):
            raise TypeError("retriever must provide search(request)")
        if not callable(getattr(provider, "generate", None)):
            raise TypeError("provider must provide generate(request)")
        if not isinstance(registry, PromptRegistry):
            raise TypeError("registry must be a PromptRegistry")
        self._retriever = retriever
        self._provider = provider
        self._registry = registry

    def answer(
        self, request: RetrievalRequest | HybridRequest, options: RagOptions
    ) -> RagResult:
        """Retrieve, assemble, and either abstain or generate.

        Raises (unchanged, never converted into an abstention):
            TypeError: ``request`` or ``options`` has the wrong type.
            PromptError: Unknown or invalid prompt version (before retrieval);
                prompt rendering failures (before generation).
            RetrievalError, DatabaseConfigError, DatabaseConnectionError:
                From the retriever (before generation).
            IncompatibleEmbeddingSpaceError, ContextAssemblyError: The
                response does not match the request or is malformed.
            ProviderError: From the provider. A provider that returns
                something other than a ``GenerationResponse`` raises
                ``ProviderResponseError``.
        """
        if not isinstance(request, (RetrievalRequest, HybridRequest)):
            raise TypeError("request must be a RetrievalRequest or HybridRequest")
        if not isinstance(options, RagOptions):
            raise TypeError("options must be RagOptions")
        started = time.perf_counter()

        # Resolve the version once, in the registry used later for rendering.
        template = self._registry.get(GROUNDED_ANSWER, options.prompt_version)

        stage = time.perf_counter()
        response = self._retriever.search(request)
        retrieval_ms = _ms(stage)
        check_response(request, response)

        stage = time.perf_counter()
        context = assemble_context(response, max_chars=options.max_context_chars)
        assembly_ms = _ms(stage)

        if context.is_empty:
            # No retrieved chunks, or none fit the budget: two different
            # outcomes, neither of which calls the provider. The budget is never
            # raised, no chunk is truncated and retrieval is not retried.
            exhausted = context.unique_chunks > 0
            result = RagResult(
                question=request.query,
                status="context_budget_exhausted"
                if exhausted
                else "insufficient_evidence",
                answer=(
                    CONTEXT_BUDGET_EXHAUSTED_ANSWER
                    if exhausted
                    else INSUFFICIENT_EVIDENCE_ANSWER
                ),
                retrieval=response,
                context=context,
                prompt=None,
                generation=None,
                timings=RagTimings(retrieval_ms, assembly_ms, None, None, _ms(started)),
            )
            self._log(result)
            return result

        stage = time.perf_counter()
        built = build_generation_request(
            GROUNDED_ANSWER,
            {"question": request.query, "context": context.context},
            version=template.version,
            max_tokens=options.max_output_tokens,
            registry=self._registry,
        )
        prompt_ms = _ms(stage)

        stage = time.perf_counter()
        generation = self._provider.generate(built.request)
        generation_ms = _ms(stage)
        if not isinstance(generation, GenerationResponse):
            raise ProviderResponseError(
                "the provider did not return a GenerationResponse"
            )

        status = classify(generation)
        result = RagResult(
            question=request.query,
            status=status,
            answer="" if status == "empty_output" else generation.text,
            retrieval=response,
            context=context,
            prompt=built.prompt,
            generation=generation,
            timings=RagTimings(
                retrieval_ms, assembly_ms, prompt_ms, generation_ms, _ms(started)
            ),
        )
        self._log(result)
        return result

    @staticmethod
    def _log(result: RagResult) -> None:
        # Explicitly trusted values only: status, counts, timings, token counts,
        # the normalized finish reason and the validated prompt version. Never
        # the question, evidence, prompt, answer, or provider-supplied strings
        # such as the model or provider name.
        c, t = result.context, result.timings
        usage = result.usage
        version = None if result.prompt is None else result.prompt.version
        logger.info(
            "rag %s: chunk_set=%d results=%d included=%d excluded=%d "
            "context_chars=%d prompt_version=%s finish=%s tokens_in=%s "
            "tokens_out=%s; retrieval %.1f ms, assembly %.1f ms, prompt %s ms, "
            "generation %s ms, total %.1f ms",
            result.status,
            result.collection.chunk_set_id,
            c.input_chunks,
            c.included_chunks,
            c.excluded_chunks,
            c.context_chars,
            "-"
            if version is None
            else (version if _PROMPT_VERSION.fullmatch(version) else "<invalid>"),
            result.finish_reason or "-",
            "-" if usage is None else usage.input_tokens,
            "-" if usage is None else usage.output_tokens,
            t.retrieval_ms,
            t.assembly_ms,
            "-" if t.prompt_ms is None else f"{t.prompt_ms:.1f}",
            "-" if t.generation_ms is None else f"{t.generation_ms:.1f}",
            t.total_ms,
        )
