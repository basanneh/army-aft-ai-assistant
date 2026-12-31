"""What one application worker holds while it serves requests (AFT-024).

:func:`production_runtime` builds the real services once per worker and closes
what it opened. Tests pass another factory to ``create_app`` and never reach
it. Nothing is loaded or connected when this module is imported.

Concurrency: FastAPI runs the synchronous endpoint in a pool of threads that
share these objects.

- ``EmbeddingService`` is documented as not thread-safe, so
  :class:`SerializedEmbeddings` runs one query encoding at a time. The lock
  is not held during database work or generation.
- Every retriever opens a connection per search. The BM25 index never changes
  after startup, so it needs no lock; the Anthropic client is thread-safe;
  ``RagService`` and the prompt
  registry are never changed after construction.
- :class:`RequestLimiter` bounds the requests in progress, and so the
  simultaneous paid calls. A full server rejects at once; it never queues.

All limits are per worker process.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from backend.api.observability import configure_logging, protect_sdk_logs
from backend.api.settings import PROMPT_VERSION, ApiSettings
from backend.embeddings import EmbeddingService
from backend.llm import ClaudeProvider, LLMProvider
from backend.prompts import DEFAULT_PROMPT_REGISTRY, GROUNDED_ANSWER
from backend.rag import RagOptions, RagResult, RagService
from backend.retrieval import (
    Bm25Retriever,
    HybridRequest,
    HybridRetriever,
    RetrievalRequest,
    SemanticRetriever,
)

STARTUP_QUERY = "startup check"
"""Fixed text for the read-only collection check; not a user question."""


class ServerBusyError(RuntimeError):
    """Every request permit is in use."""


class AnswerService(Protocol):
    """What the endpoint needs. :class:`~backend.rag.RagService` satisfies it."""

    def answer(
        self, request: RetrievalRequest | HybridRequest, options: RagOptions
    ) -> RagResult: ...


class RequestLimiter:
    """At most ``limit`` requests in progress, with no waiting."""

    def __init__(self, limit: int) -> None:
        self._permits = threading.BoundedSemaphore(limit)

    @contextmanager
    def permit(self) -> Iterator[None]:
        """Hold one permit; always released, also when the body raises."""
        if not self._permits.acquire(blocking=False):
            raise ServerBusyError("no request permit is available")
        try:
            yield
        finally:
            self._permits.release()


class SerializedEmbeddings:
    """The query-side of an ``EmbeddingService``, one encoding at a time."""

    def __init__(self, service: EmbeddingService) -> None:
        self._service = service
        self._lock = threading.Lock()

    @property
    def fingerprint(self) -> str:
        return self._service.fingerprint

    def embed_query(self, text: str) -> np.ndarray:
        with self._lock:
            return self._service.embed_query(text)


@dataclass(frozen=True, slots=True)
class ApiRuntime:
    """The initialized service, its settings and its request limiter."""

    service: AnswerService
    settings: ApiSettings
    limiter: RequestLimiter = field(init=False)

    def __post_init__(self) -> None:
        limiter = RequestLimiter(self.settings.max_concurrent_requests)
        object.__setattr__(self, "limiter", limiter)


RuntimeFactory = Callable[[], AbstractContextManager[ApiRuntime]]


def build_runtime(
    settings: ApiSettings,
    provider: LLMProvider,
    *,
    load_embeddings: Callable[[], EmbeddingService] = EmbeddingService.load,
) -> ApiRuntime:
    """Load the cached model, then verify the configured collection.

    The check is one ordinary Top-1 search, so it applies exactly the schema,
    collection, embedding-space and completeness rules every request gets. It
    runs in the retriever's read-only transaction. The provider is stored and
    never called; the caller keeps ownership of it.

    The BM25 index is built only for the hybrid strategy. If that fails, startup
    fails: the server never falls back to semantic retrieval.
    """
    DEFAULT_PROMPT_REGISTRY.get(GROUNDED_ANSWER, PROMPT_VERSION)
    embeddings = SerializedEmbeddings(load_embeddings())
    # SemanticRetriever uses only ``fingerprint`` and ``embed_query``.
    semantic = SemanticRetriever(embeddings)  # type: ignore[arg-type]
    retriever: SemanticRetriever | HybridRetriever = semantic
    if settings.retrieval_strategy == "hybrid":
        retriever = HybridRetriever(
            semantic, Bm25Retriever.build(settings.chunk_set_id)
        )
    retriever.search(settings.retrieval_request(STARTUP_QUERY, top_k=1))
    return ApiRuntime(service=RagService(retriever, provider), settings=settings)


@contextmanager
def production_runtime() -> Iterator[ApiRuntime]:
    """Real services from the environment. There is no mock fallback.

    Cheap checks come first, so a missing key fails before the slow model
    load. The Claude client is closed on shutdown and after a failed startup.
    """
    configure_logging()
    protect_sdk_logs()
    settings = ApiSettings.from_env()
    provider = ClaudeProvider.from_env()
    try:
        yield build_runtime(settings, provider)
    finally:
        provider.close()
