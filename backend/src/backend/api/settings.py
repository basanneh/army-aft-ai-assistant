"""Server-controlled API settings (AFT-024).

Read once at startup from the environment; clients can change none of them.
Error messages name the variable and the rule, never the value.

Top-K 10 is the retrieval depth evaluated in AFT-015. The context budget,
output-token limit and concurrency limit are provisional operating values:
their effect on answer quality is unmeasured until AFT-040. The library
defaults (semantic Top-K 5, prompt 1.1.0) are separate and unchanged.

Retrieval is semantic unless ``AFT_RETRIEVAL_STRATEGY=hybrid``. Hybrid takes
20 candidates per method and the rank constant 60 (AFT-016), which are not
settings.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, get_args

from backend.llm import CLAUDE_MODELS, DEFAULT_CLAUDE_MODEL
from backend.rag import RagOptions
from backend.retrieval import (
    DEFAULT_CANDIDATE_K,
    MAX_TOP_K,
    HybridRequest,
    RetrievalRequest,
)

PROMPT_VERSION = "1.2.0"
"""``grounded_answer`` version with citation rules, selected explicitly. The
registry's global default stays 1.1.0."""

RetrievalStrategy = Literal["semantic", "hybrid"]
DEFAULT_RETRIEVAL_STRATEGY: RetrievalStrategy = "semantic"

DEFAULT_API_TOP_K = 10
DEFAULT_MAX_CONTEXT_CHARS = 12_000
DEFAULT_MAX_OUTPUT_TOKENS = 1_024
DEFAULT_MAX_CONCURRENT_REQUESTS = 4

MAX_CONTEXT_CHARS = 200_000
MAX_CONCURRENT_REQUESTS = 32
"""Below the 40 threads that serve synchronous endpoints, so a full server
still has threads left to reject further requests immediately."""
MAX_CHUNK_SET_ID = 2**63 - 1

_INTEGER = re.compile(r"[0-9]{1,19}")
_FINGERPRINT = re.compile(r"[0-9a-f]{64}")


class ApiConfigError(RuntimeError):
    """A server setting is missing or invalid."""


def _integer(
    env: Mapping[str, str], name: str, high: int, default: int | None = None
) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        if default is None:
            raise ApiConfigError(f"{name} is not set (see .env.example)")
        return default
    if not _INTEGER.fullmatch(raw) or not 1 <= int(raw) <= high:
        raise ApiConfigError(f"{name} must be an integer in 1..{high}")
    return int(raw)


@dataclass(frozen=True, slots=True)
class ApiSettings:
    """Validated settings. The model name is the provider's default."""

    chunk_set_id: int
    space_fingerprint: str
    top_k: int = DEFAULT_API_TOP_K
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS
    retrieval_strategy: RetrievalStrategy = DEFAULT_RETRIEVAL_STRATEGY

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> ApiSettings:
        """Read ``AFT_*`` variables. A blank value counts as unset.

        Raises:
            ApiConfigError: A required variable is missing or a value is invalid.
        """
        env = os.environ if environ is None else environ
        fingerprint = env.get("AFT_EMBEDDING_FINGERPRINT", "").strip()
        if not _FINGERPRINT.fullmatch(fingerprint):
            raise ApiConfigError(
                "AFT_EMBEDDING_FINGERPRINT must be set to the complete "
                "64-character lower-case hex embedding-space fingerprint"
            )
        strategy = (
            env.get("AFT_RETRIEVAL_STRATEGY", "").strip() or DEFAULT_RETRIEVAL_STRATEGY
        )
        if strategy not in get_args(RetrievalStrategy):
            raise ApiConfigError("AFT_RETRIEVAL_STRATEGY must be semantic or hybrid")
        top_k = _integer(env, "AFT_TOP_K", MAX_TOP_K, DEFAULT_API_TOP_K)
        if strategy == "hybrid" and top_k > DEFAULT_CANDIDATE_K:
            raise ApiConfigError(
                f"AFT_TOP_K must be at most {DEFAULT_CANDIDATE_K} with hybrid retrieval"
            )
        return cls(
            chunk_set_id=_integer(env, "AFT_CHUNK_SET_ID", MAX_CHUNK_SET_ID),
            space_fingerprint=fingerprint,
            top_k=top_k,
            retrieval_strategy=strategy,
            max_context_chars=_integer(
                env,
                "AFT_MAX_CONTEXT_CHARS",
                MAX_CONTEXT_CHARS,
                DEFAULT_MAX_CONTEXT_CHARS,
            ),
            # Checked here because the provider would only reject it after
            # retrieval had already run (AFT-022 F3).
            max_output_tokens=_integer(
                env,
                "AFT_MAX_OUTPUT_TOKENS",
                CLAUDE_MODELS[DEFAULT_CLAUDE_MODEL].max_output_tokens,
                DEFAULT_MAX_OUTPUT_TOKENS,
            ),
            max_concurrent_requests=_integer(
                env,
                "AFT_MAX_CONCURRENT_REQUESTS",
                MAX_CONCURRENT_REQUESTS,
                DEFAULT_MAX_CONCURRENT_REQUESTS,
            ),
        )

    def retrieval_request(
        self, question: str, *, top_k: int | None = None
    ) -> RetrievalRequest | HybridRequest:
        """The configured strategy's request. The strategy is the server's."""
        request = (
            HybridRequest if self.retrieval_strategy == "hybrid" else RetrievalRequest
        )
        return request(
            query=question,
            chunk_set_id=self.chunk_set_id,
            space_fingerprint=self.space_fingerprint,
            top_k=self.top_k if top_k is None else top_k,
        )

    def rag_options(self) -> RagOptions:
        return RagOptions(
            max_context_chars=self.max_context_chars,
            max_output_tokens=self.max_output_tokens,
            prompt_version=PROMPT_VERSION,
        )
