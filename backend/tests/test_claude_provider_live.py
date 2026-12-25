"""AFT-019: optional real-API smoke test for ClaudeProvider (paid, network).

Skipped unless AFT_CLAUDE_LIVE=1 and ANTHROPIC_API_KEY are set. One short
request (max_tokens=32) to claude-haiku-5-5. Never run in CI by default.
"""

from __future__ import annotations

import os

import pytest

from backend.llm import ChatMessage, ClaudeProvider, GenerationRequest

pytestmark = pytest.mark.skipif(
    os.environ.get("AFT_CLAUDE_LIVE") != "1"
    or not os.environ.get("ANTHROPIC_API_KEY", "").strip(),
    reason="set AFT_CLAUDE_LIVE=1 and ANTHROPIC_API_KEY to run (paid API call)",
)


def test_live_generation() -> None:
    provider = ClaudeProvider.from_env()
    response = provider.generate(
        GenerationRequest(
            messages=(ChatMessage(role="user", content="Reply with the word: ready"),),
            max_tokens=32,
        )
    )
    assert response.provider == "claude"
    assert response.model.startswith("claude-haiku-5-5")
    assert response.finish_reason in ("stop", "length")
    assert response.usage is not None and response.usage.output_tokens > 0
    assert response.latency_ms > 0
