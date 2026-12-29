"""The FastAPI application factory (AFT-024).

Development server, from ``backend/``::

    uvicorn --factory backend.api.app:create_app --host 127.0.0.1 --no-access-log

There is no module-level application: importing this module, or calling
:func:`create_app`, loads no model, reads no setting and opens no connection.
That happens in the lifespan, once per worker, before the first request.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.api.errors import register_exception_handlers
from backend.api.observability import RequestMiddleware
from backend.api.routes import router
from backend.api.runtime import RuntimeFactory, production_runtime
from backend.api.settings import ApiConfigError
from backend.database import DatabaseConfigError, DatabaseConnectionError
from backend.embeddings import EmbeddingConfigError, ModelLoadError
from backend.llm import ProviderError
from backend.retrieval import RetrievalError

_OPERATOR_ERRORS = (
    ApiConfigError,
    DatabaseConfigError,
    DatabaseConnectionError,
    EmbeddingConfigError,
    ModelLoadError,
    ProviderError,
    RetrievalError,
)
"""Errors whose own messages are already sanitized and tell the operator what
to fix."""


class StartupError(RuntimeError):
    """The application could not start. The server logs this message."""


def create_app(*, runtime_factory: RuntimeFactory = production_runtime) -> FastAPI:
    """Build the application. ``runtime_factory`` is entered once at startup
    and exited once at shutdown; it owns whatever it opens."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Blocking here is intended: no request is served before startup ends.
        context = runtime_factory()
        try:
            runtime = context.__enter__()
        except Exception as error:
            # Uvicorn logs the startup traceback, so an unrecognized error is
            # reduced to its type and never chained.
            reason = (
                str(error)
                if isinstance(error, _OPERATOR_ERRORS)
                else f"unexpected {type(error).__name__}"
            )
            raise StartupError(f"startup failed: {reason}") from None
        try:
            app.state.runtime = runtime
            yield
        finally:
            del app.state.runtime
            context.__exit__(None, None, None)

    app = FastAPI(
        title="Army Fitness AI API",
        version="1",
        description="Unofficial. Not affiliated with or endorsed by the U.S. Army.",
        lifespan=lifespan,
        # FastAPI's own telemetry records exception messages and stack traces,
        # and FASTAPI_OTEL_AUTO_CONFIGURE could enable it from outside.
        telemetry={
            "tracing": False,
            "metrics": False,
            "logs": False,
            "auto_configure": False,
        },
    )
    app.add_middleware(RequestMiddleware)
    register_exception_handlers(app)
    app.include_router(router)
    return app
