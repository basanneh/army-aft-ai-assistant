"""The API for the frontend's opt-in integration tests (FE-006). Tests only.

Real FastAPI application, database and retrieval; always ``MockProvider``. The
frontend's Playwright configuration starts it, from ``backend/``::

    .venv/bin/python tests/e2e_server.py 8273

It cannot make a paid call: no Claude client is created, Anthropic settings are
removed from the environment, and Python connections that leave this computer
are refused. Transactions are read-only by default, which prevents accidental
writes; the database role could still write.

Special questions (``e2e: ...``) select what the mock model returns. Every other
question gets a normal answer.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

LOOPBACK = {"127.0.0.1", "::1", "localhost"}
DATABASE_SETTINGS = {"PGHOST", "PGPORT", "PGDATABASE", "PGUSER", "PGPASSWORD"}


def prepare_environment() -> None:
    """Runs before any backend import."""
    for name in list(os.environ):
        if name.startswith(("ANTHROPIC_", "CLAUDE_", "AFT_")):
            del os.environ[name]
    env_file = Path(__file__).resolve().parents[2] / ".env"
    if env_file.exists():
        # Only the database settings: the file may also hold an API key.
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.strip().partition("=")
            if name in DATABASE_SETTINGS:
                os.environ.setdefault(name, value.strip().strip("'\""))
    if os.environ.get("PGHOST", "") not in LOOPBACK:
        sys.exit("e2e_server: PGHOST must be this computer")
    # A service file could replace the checked host.
    os.environ.pop("PGSERVICE", None)
    os.environ.pop("PGHOSTADDR", None)
    os.environ["PGOPTIONS"] = "-c default_transaction_read_only=on"
    os.environ["HF_HUB_OFFLINE"] = "1"


def refuse_external_connections(event: str, args: tuple[Any, ...]) -> None:
    """An audit hook: it sees every connection and cannot be removed."""
    if event == "socket.connect" and isinstance(args[1], tuple):
        host = args[1][0]
    elif event == "socket.getaddrinfo":
        host = args[0]
    else:
        return
    if host not in LOOPBACK:
        raise ConnectionRefusedError("e2e_server: external connection refused")


prepare_environment()
sys.addaudithook(refuse_external_connections)

import uvicorn  # noqa: E402
from psycopg.errors import ReadOnlySqlTransaction  # noqa: E402
from test_rag_service_real import BASELINE  # noqa: E402
from test_vector_ingestion_real_model import GOLDEN_SPACE  # noqa: E402

from backend.api.app import create_app  # noqa: E402
from backend.api.observability import configure_logging  # noqa: E402
from backend.api.runtime import ApiRuntime, build_runtime  # noqa: E402
from backend.api.settings import ApiSettings  # noqa: E402
from backend.database import connect  # noqa: E402
from backend.llm import (  # noqa: E402
    MockProvider,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from backend.rag import RagOptions, RagResult, RagService  # noqa: E402
from backend.retrieval import (  # noqa: E402
    RetrievalRequest,
    RetrievalResponse,
    SemanticRetriever,
)

SECRET = "Internal text that no user may see"
NORMAL = "Placeholder \U0001f600 [Source 1]. Then [Source 2] and [Source 1]."


def _error(kind: type) -> dict[str, Any]:
    return {"error": kind(SECRET, provider="mock")}


MODEL_OUTPUT: dict[str, dict[str, Any]] = {
    "e2e: invalid": {"text": "Good [Source 1], unknown [Source 99], bad [Source 0]."},
    "e2e: no references": {"text": "Placeholder without references."},
    "e2e: incomplete": {"text": "Partial [Source 1] and", "finish_reason": "length"},
    "e2e: empty": {"text": " \n"},
    "e2e: timeout": _error(ProviderTimeoutError),
    "e2e: unavailable": _error(ProviderUnavailableError),
    "e2e: unusable": _error(ProviderResponseError),
}


class NoResults:
    """Forced: real retrieval practically always returns something."""

    def __init__(self, retriever: SemanticRetriever) -> None:
        self._retriever = retriever

    def search(self, request: RetrievalRequest) -> RetrievalResponse:
        found = self._retriever.search(request)
        return RetrievalResponse(found.collection, (), found.timings)


class Scenarios:
    """The real service, with the mock output that a question selects."""

    def __init__(self, service: RagService) -> None:
        self._retriever = service._retriever

    def answer(self, request: RetrievalRequest, options: RagOptions) -> RagResult:
        question = request.query
        provider = MockProvider(**MODEL_OUTPUT.get(question, {"text": NORMAL}))
        retriever: Any = self._retriever
        if question == "e2e: no passages":
            retriever = NoResults(retriever)
        if question == "e2e: no room":
            options = replace(options, max_context_chars=1)
        return RagService(retriever, provider).answer(request, options)


def collection_id() -> int:
    """The evaluated r07 collection. Also proves that writes are refused."""
    checkpoint = json.loads(BASELINE.read_bytes())["runs"]["r07"]["checkpoint_sha256"]
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT chunk_set_id FROM aft.chunk_sets WHERE checkpoint_sha256 = %s",
            (checkpoint,),
        )
        row = cur.fetchone()
        if row is None:
            sys.exit("e2e_server: the r07 collection is not ingested")
        try:
            # It matches no row, so it would change nothing even if allowed.
            cur.execute("UPDATE aft.chunk_sets SET checkpoint_sha256 = '' WHERE false")
        except ReadOnlySqlTransaction:
            conn.rollback()
        else:
            sys.exit("e2e_server: the database connection is not read-only")
    return row[0]


@contextmanager
def mock_runtime() -> Iterator[ApiRuntime]:
    configure_logging()
    settings = ApiSettings(collection_id(), GOLDEN_SPACE)
    runtime = build_runtime(settings, MockProvider())
    assert isinstance(runtime.service, RagService)
    yield ApiRuntime(Scenarios(runtime.service), settings)  # type: ignore[arg-type]


if __name__ == "__main__":
    uvicorn.run(
        create_app(runtime_factory=mock_runtime),
        host="127.0.0.1",
        port=int(sys.argv[1]),
        access_log=False,
    )
