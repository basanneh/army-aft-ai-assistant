"""The API in its container, with ``MockProvider`` (AFT-025). Tests only.

``compose.mock.yaml`` mounts and starts this file; it is not in the image. The
settings, model, database and retrieval are those of the real server. No Claude
client is created, so no request can cost money.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import uvicorn

from backend.api.app import create_app
from backend.api.observability import configure_logging
from backend.api.runtime import ApiRuntime, build_runtime
from backend.api.settings import ApiSettings
from backend.llm import MockProvider

ANSWER = "Simulated answer [Source 1]. More [Source 2] and [Source 1]."


@contextmanager
def mock_runtime() -> Iterator[ApiRuntime]:
    configure_logging()
    yield build_runtime(ApiSettings.from_env(), MockProvider(text=ANSWER))


if __name__ == "__main__":
    uvicorn.run(
        create_app(runtime_factory=mock_runtime),
        host="0.0.0.0",
        port=8000,
        access_log=False,
    )
