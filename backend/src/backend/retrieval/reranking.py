"""Cross-encoder reranking of retrieved candidates (AFT-017).

A bi-encoder (AFT-011) embeds the query and each chunk **separately** and
compares the vectors; a cross-encoder reads the query and one passage
**together** (``[CLS] query [SEP] passage [SEP]``), so every token of the
query can attend to every token of the passage, and outputs one relevance
score per pair. That is more precise and far more expensive: one full
transformer pass per candidate, at query time, so it can only reorder a short
candidate list that a cheaper retriever produced.

:class:`RerankingService` holds one pinned, reused
``cross-encoder/ms-marco-MiniLM-L6-v2`` model. Each :meth:`~RerankingService.rerank`
call:

1. validates the query (same rules as lexical and hybrid requests), ``top_k``
   and every candidate: type, an ordered strictly increasing retrieval rank,
   one collection, no duplicate ``(chunk_set_id, chunk_id)``;
2. counts the exact tokens of every query-passage pair with the model's own
   tokenizer, special tokens included, never truncated; **if any pair exceeds
   the model's sequence limit the whole request is rejected**
   (:class:`RerankTokenLimitError`): no candidate is skipped, nothing is
   truncated and there is no fallback to the retrieval order;
3. scores the pairs in explicit batches of ``batch_size``;
4. validates the scores (one finite value per pair) and sorts by descending
   score, then original retrieval rank, then chunk key (a total order).

Scores are **relevance logits** (the model's output layer is linear, no
sigmoid): higher means more relevant *to this query*. They are not
calibrated probabilities and are comparable only within one query.

Retrieved chunk text is untrusted document content: it is only tokenized and
scored, never executed or interpreted. Logs and errors contain counts,
indexes and model ids, never query or chunk text.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from typing import Any, Protocol, Self

import numpy as np

from backend.embeddings.models import (
    DEFAULT_DEVICE,
    ModelLoadError,
    apply_offline_mode,
    offline_mode_active,
)
from backend.retrieval.models import (
    MAX_TOP_K,
    ChunkSource,
    HybridChunk,
    RetrievalError,
    RetrievedChunk,
    _check_query,
    _is_int,
)

logger = logging.getLogger(__name__)

DEFAULT_RERANK_BATCH_SIZE = 16
"""Experimental starting value (AFT-017), not a tuned setting."""
MAX_RERANK_BATCH_SIZE = 256
MAX_RERANK_CANDIDATES = MAX_TOP_K
MAX_PASSAGE_CHARS = 20_000
"""Checked before tokenizing, as in the embedding service; real chunks are
about 1000 characters and the token budget rejects far less."""

_REVISION = re.compile(r"^[0-9a-f]{40}$")
_PROBE_WORD = "word"


class RerankingError(RetrievalError):
    """Reranking failed (a ``RetrievalError``, so callers handle it alike)."""


class RerankerConfigError(RerankingError, ValueError):
    """The reranker model or service configuration is invalid."""


class RerankInputError(RerankingError, ValueError):
    """The query, candidates, ``top_k`` or ``batch_size`` is invalid."""


class RerankTokenLimitError(RerankInputError):
    """A query-passage pair exceeds the model's token budget."""

    def __init__(self, index: int, tokens: int, limit: int) -> None:
        super().__init__(
            f"candidate {index}: the query-passage pair has {tokens} tokens "
            f"(special tokens included); the limit is {limit}. The request is "
            "rejected: nothing is truncated or skipped"
        )
        self.index = index
        self.tokens = tokens
        self.limit = limit


class RerankScoreError(RerankingError):
    """The model returned scores of the wrong count, shape or value."""


@dataclass(frozen=True, slots=True)
class RerankerSpec:
    """A cross-encoder pinned to an exact Hub revision.

    ``license`` records the model card's front matter at ``revision``; it is
    not a legal opinion and does not settle training-data terms (see the
    README, "Cross-Encoder Reranking").
    """

    model_id: str
    revision: str
    license: str
    license_source: str
    base_model: str
    training_data: str
    max_position_embeddings: int
    max_length: int
    num_labels: int


_CE = "cross-encoder/ms-marco-MiniLM-L6-v2"
_CE_REV = "233902d25c440f23af6f7d6e94d2946bac0bee0a"

MS_MARCO_MINILM_L6 = RerankerSpec(
    model_id=_CE,
    revision=_CE_REV,
    license="Apache-2.0",
    license_source=(
        f"https://huggingface.co/{_CE}/blob/{_CE_REV}/README.md "
        "(front matter: license: apache-2.0)"
    ),
    base_model="cross-encoder/ms-marco-MiniLM-L12-v2",
    training_data="MS MARCO Passage Ranking (sentence-transformers/msmarco)",
    max_position_embeddings=512,
    max_length=512,
    num_labels=1,
)
DEFAULT_RERANKER = MS_MARCO_MINILM_L6


def validate_reranker_spec(spec: RerankerSpec) -> None:
    if not _REVISION.fullmatch(spec.revision):
        raise RerankerConfigError(
            f"{spec.model_id}: revision must be a full 40-character commit SHA"
        )
    if not 1 <= spec.max_length <= spec.max_position_embeddings or spec.num_labels != 1:
        raise RerankerConfigError(f"{spec.model_id}: inconsistent reranker spec")


@dataclass(frozen=True, slots=True)
class RerankerDescription:
    """What the loaded cross-encoder actually is, read from the live object."""

    model_id: str
    revision: str
    architecture: str
    num_labels: int
    activation: str
    max_length: int
    max_position_embeddings: int
    tokenizer: str
    vocab_size: int
    do_lower_case: bool
    truncation_side: str
    device: str


def describe_reranker(model: Any, spec: RerankerSpec) -> RerankerDescription:
    tokenizer = model.tokenizer
    config = model.config
    return RerankerDescription(
        model_id=spec.model_id,
        revision=spec.revision,
        architecture=",".join(getattr(config, "architectures", None) or ()),
        num_labels=int(model.num_labels),
        activation=type(model.activation_fn).__name__,
        max_length=int(model.max_seq_length),
        max_position_embeddings=int(config.max_position_embeddings),
        tokenizer=type(tokenizer).__name__,
        vocab_size=len(tokenizer),
        do_lower_case=bool(getattr(tokenizer, "do_lower_case", False)),
        truncation_side=str(tokenizer.truncation_side),
        device=str(model.device),
    )


def load_cross_encoder(spec: RerankerSpec, *, offline: bool) -> Any:
    """Load a pinned cross-encoder on CPU: no remote code, safetensors only.

    With ``offline`` the model must already be in the local Hugging Face
    cache (``local_files_only``); nothing is downloaded.
    """
    validate_reranker_spec(spec)
    from sentence_transformers import CrossEncoder  # lazy: heavy import

    return CrossEncoder(
        spec.model_id,
        revision=spec.revision,
        device=DEFAULT_DEVICE,
        trust_remote_code=False,
        local_files_only=offline,
        model_kwargs={"use_safetensors": True},
        max_length=spec.max_length,
    )


def _load_message(spec: RerankerSpec, offline: bool, error: Exception) -> str:
    # Only the exception type: library messages can contain paths or URLs.
    where = f"{spec.model_id}@{spec.revision[:12]}"
    if offline:
        return (
            f"cannot load {where} offline ({type(error).__name__}). It must "
            "already be in the local Hugging Face cache (HF_HOME): download "
            "it once with network access as described in the README "
            "('Cross-Encoder Reranking'), then retry."
        )
    return f"cannot load {where} ({type(error).__name__}); check network access"


# --- candidates and results ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RerankCandidate:
    """One retrieved chunk to rerank, with its complete original result.

    ``original`` is the retriever's own result object (``RetrievedChunk`` or
    ``HybridChunk``), kept unchanged so every citation field and score
    (including hybrid's per-method ranks) survives reranking.
    """

    source: ChunkSource
    retrieval_rank: int
    retrieval_score: float
    retrieval_score_name: str
    original: Any

    @property
    def key(self) -> tuple[int, str]:
        return (self.source.chunk_set_id, self.source.chunk_id)

    @classmethod
    def from_semantic(cls, chunk: RetrievedChunk) -> Self:
        source = ChunkSource(
            **{f.name: getattr(chunk, f.name) for f in fields(ChunkSource)}
        )
        return cls(source, chunk.rank, chunk.similarity, "similarity", chunk)

    @classmethod
    def from_hybrid(cls, chunk: HybridChunk) -> Self:
        return cls(chunk.source, chunk.rank, chunk.rrf_score, "rrf_score", chunk)


@dataclass(frozen=True, slots=True)
class RerankedChunk:
    """One reranked result. ``rerank_score`` is a relevance logit, not a
    probability; the original retrieval rank and score are in
    ``candidate``."""

    rank: int
    rerank_score: float
    candidate: RerankCandidate

    @property
    def source(self) -> ChunkSource:
        return self.candidate.source


@dataclass(frozen=True, slots=True)
class RerankTimings:
    validation_ms: float
    """Input checks and exact pair token counting."""
    inference_ms: float
    total_ms: float


@dataclass(frozen=True, slots=True)
class RerankResult:
    results: tuple[RerankedChunk, ...]
    """At most ``top_k`` unique candidates, by descending score."""
    scored: int
    """Pairs scored (every candidate; ``top_k`` only limits the output)."""
    max_pair_tokens: int
    """Largest pair token count (0 for no candidates)."""
    timings: RerankTimings


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: Sequence[RerankCandidate], *, top_k: int
    ) -> RerankResult: ...


def _check_int(name: str, value: Any, high: int) -> None:
    if not _is_int(value) or not 1 <= value <= high:
        raise RerankInputError(f"{name} must be an integer in 1..{high}, not {value!r}")


def check_candidates(candidates: Any) -> tuple[RerankCandidate, ...]:
    """Ordered, unique candidates from one collection.

    Raises:
        RerankInputError: Not a sequence of ``RerankCandidate``, too many,
            ranks not strictly increasing, mixed collections, a duplicate
            chunk, or empty or oversized passage text.
    """
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise RerankInputError("candidates must be a sequence of RerankCandidate")
    if len(candidates) > MAX_RERANK_CANDIDATES:
        raise RerankInputError(
            f"{len(candidates)} candidates; the limit is {MAX_RERANK_CANDIDATES}"
        )
    seen: set[tuple[int, str]] = set()
    previous = 0
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, RerankCandidate) or not isinstance(
            candidate.source, ChunkSource
        ):
            raise RerankInputError(f"candidate {index} is not a RerankCandidate")
        if (
            not _is_int(candidate.retrieval_rank)
            or candidate.retrieval_rank <= previous
        ):
            raise RerankInputError(
                f"candidate {index}: retrieval ranks must be strictly increasing "
                "positive integers (candidates in retrieval order)"
            )
        previous = candidate.retrieval_rank
        if candidate.key[0] != candidates[0].source.chunk_set_id:
            raise RerankInputError(
                f"candidate {index} is from another chunk set; one collection only"
            )
        if candidate.key in seen:
            raise RerankInputError(f"candidate {index} duplicates an earlier chunk")
        seen.add(candidate.key)
        text = candidate.source.text
        if not isinstance(text, str) or not text.strip():
            raise RerankInputError(f"candidate {index} has empty passage text")
        if len(text) > MAX_PASSAGE_CHARS:
            raise RerankInputError(
                f"candidate {index} has {len(text)} characters; the limit is "
                f"{MAX_PASSAGE_CHARS}"
            )
    return tuple(candidates)


def order(
    candidates: Sequence[RerankCandidate], scores: Sequence[float]
) -> list[tuple[float, RerankCandidate]]:
    """Descending score, then original retrieval rank, then chunk key."""
    return sorted(
        zip(scores, candidates, strict=True),
        key=lambda p: (-p[0], p[1].retrieval_rank, p[1].key),
    )


class RerankingService:
    """Scores query-passage pairs with one pinned, reused cross-encoder.

    Construct with :meth:`load` (the model loads once). The service owns the
    model: it refuses to score if the sequence limit, activation or tokenizer
    object changes afterwards. Not thread-safe.
    """

    def __init__(
        self,
        model: Any,
        *,
        spec: RerankerSpec = DEFAULT_RERANKER,
        batch_size: int = DEFAULT_RERANK_BATCH_SIZE,
    ) -> None:
        validate_reranker_spec(spec)
        _check_int("batch_size", batch_size, MAX_RERANK_BATCH_SIZE)
        live = describe_reranker(model, spec)
        problems = []
        if live.num_labels != spec.num_labels:
            problems.append(f"num_labels {live.num_labels}")
        if live.activation != "Identity":
            problems.append(f"activation {live.activation} (logits need Identity)")
        if live.max_length != spec.max_length:
            problems.append(f"max_length {live.max_length}")
        if live.max_position_embeddings != spec.max_position_embeddings:
            problems.append(f"max_position_embeddings {live.max_position_embeddings}")
        if live.device != DEFAULT_DEVICE:
            problems.append(f"device {live.device}")
        if problems:
            raise RerankerConfigError(
                f"{spec.model_id}: loaded model does not match its pinned spec "
                f"({', '.join(problems)})"
            )
        self._model = model
        self._tokenizer = model.tokenizer
        self._spec = spec
        self._batch_size = batch_size
        self._description = live
        self._check_token_budget()

    @classmethod
    def load(
        cls,
        *,
        spec: RerankerSpec = DEFAULT_RERANKER,
        batch_size: int = DEFAULT_RERANK_BATCH_SIZE,
        offline: bool = True,
        loader: Callable[..., Any] = load_cross_encoder,
    ) -> Self:
        """Load the pinned cross-encoder once and return a service reusing it.

        With ``offline`` (the default) Hugging Face network access is disabled
        before its libraries are imported; the model must already be cached.

        Raises:
            RerankerConfigError: Invalid settings, or offline mode requested
                after the Hub was imported online (or the reverse).
            ModelLoadError: The model could not be loaded (sanitized message).
        """
        validate_reranker_spec(spec)
        _check_int("batch_size", batch_size, MAX_RERANK_BATCH_SIZE)
        if not offline and offline_mode_active():
            raise RerankerConfigError(
                "online loading was requested, but Hugging Face offline mode is "
                "already active in this process and cannot be turned off"
            )
        if offline:
            try:
                apply_offline_mode()
            except RuntimeError as error:
                raise RerankerConfigError(
                    f"{error}; set HF_HUB_OFFLINE=1 before anything imports "
                    "Hugging Face libraries"
                ) from None
        start = time.perf_counter()
        try:
            model = loader(spec, offline=offline)
        except RerankerConfigError:
            raise
        except Exception as error:  # library errors vary; see _load_message
            raise ModelLoadError(_load_message(spec, offline, error)) from None
        logger.info(
            "Loaded reranker %s@%s in %.2f s (offline=%s)",
            spec.model_id,
            spec.revision[:12],
            time.perf_counter() - start,
            offline,
        )
        return cls(model, spec=spec, batch_size=batch_size)

    # --- identity -----------------------------------------------------------

    @property
    def spec(self) -> RerankerSpec:
        return self._spec

    @property
    def description(self) -> RerankerDescription:
        return self._description

    @property
    def max_length(self) -> int:
        """Effective sequence limit for a whole pair, special tokens included."""
        return self._description.max_length

    @property
    def batch_size(self) -> int:
        return self._batch_size

    # --- tokens -------------------------------------------------------------

    def pair_tokens(self, query: str, passages: Sequence[str]) -> list[int]:
        """Exact token count of each ``(query, passage)`` pair: ``[CLS]``,
        two ``[SEP]`` and both texts, never truncated."""
        if not passages:
            return []
        encoded = self._tokenizer(
            [query] * len(passages),
            list(passages),
            add_special_tokens=True,
            truncation=False,
        )
        return [len(ids) for ids in encoded["input_ids"]]

    def _inference_tokens(self, query: str, passage: str) -> int:
        features = self._model.preprocess([(query, passage)])
        return int(features["input_ids"].shape[-1])

    def _check_token_budget(self) -> None:
        """The counter must agree with the model's own preprocessing, and a
        pair of exactly ``max_length`` tokens must reach the model whole, so
        an accepted pair is never truncated."""
        counted = self.pair_tokens(_PROBE_WORD, [_PROBE_WORD])[0]
        if self._inference_tokens(_PROBE_WORD, _PROBE_WORD) != counted:
            raise RerankerConfigError(
                "the token counter and the model tokenize differently; "
                "token-budget validation would be wrong"
            )
        words = self.max_length - counted + 1  # counted = special + 2 words
        probe = " ".join([_PROBE_WORD] * words)
        if self.pair_tokens(_PROBE_WORD, [probe])[0] != self.max_length or (
            self._inference_tokens(_PROBE_WORD, probe) != self.max_length
        ):
            raise RerankerConfigError(
                "the model truncates below max_length; token-budget validation "
                "would be wrong"
            )

    def _check_unchanged(self) -> None:
        changed = []
        if self._model.tokenizer is not self._tokenizer:
            changed.append("tokenizer")
        if int(self._model.max_seq_length) != self.max_length:
            changed.append("max_length")
        if type(self._model.activation_fn).__name__ != "Identity":
            changed.append("activation")
        if changed:
            raise RerankerConfigError(
                f"the reranker model changed after the service was created "
                f"({', '.join(changed)}); create a new service"
            )

    # --- scoring ------------------------------------------------------------

    def _predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        scores = self._model.predict(
            pairs,
            batch_size=len(pairs),
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        array = np.asarray(scores)
        if array.shape != (len(pairs),):
            raise RerankScoreError(
                f"the model returned shape {array.shape} for {len(pairs)} pairs; "
                f"expected ({len(pairs)},)"
            )
        if not np.issubdtype(array.dtype, np.number):
            raise RerankScoreError(f"the model returned {array.dtype} scores")
        array = array.astype(np.float64)
        if not np.isfinite(array).all():
            raise RerankScoreError("the model returned a non-finite score")
        return array

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Scores of already validated pairs, in explicit batches, input order."""
        scores: list[float] = []
        for start in range(0, len(passages), self._batch_size):
            batch = passages[start : start + self._batch_size]
            scores.extend(float(s) for s in self._predict([(query, p) for p in batch]))
        if len(scores) != len(passages) or not all(map(math.isfinite, scores)):
            raise RerankScoreError("score count does not match the pairs")
        return scores

    def rerank(
        self, query: str, candidates: Sequence[RerankCandidate], *, top_k: int
    ) -> RerankResult:
        """Rerank ``candidates`` for ``query``; return at most ``top_k``.

        An empty candidate list returns no results without running the model.

        Raises:
            RerankInputError: Invalid query, ``top_k`` or candidates.
            RerankTokenLimitError: A pair exceeds :attr:`max_length`.
            RerankScoreError: Invalid model output.
            RerankerConfigError: The model changed after construction.
        """
        started = time.perf_counter()
        try:
            _check_query(query)
        except RetrievalError as error:
            raise RerankInputError(str(error)) from None
        _check_int("top_k", top_k, MAX_RERANK_CANDIDATES)
        candidates = check_candidates(candidates)
        self._check_unchanged()
        passages = [c.source.text for c in candidates]
        counts = self.pair_tokens(query, passages)
        for index, tokens in enumerate(counts):
            if tokens > self.max_length:
                raise RerankTokenLimitError(index, tokens, self.max_length)
        validated = time.perf_counter()
        scores = self.score(query, passages) if candidates else []
        inferred = time.perf_counter()
        results = tuple(
            RerankedChunk(rank=i, rerank_score=s, candidate=c)
            for i, (s, c) in enumerate(order(candidates, scores)[:top_k], start=1)
        )
        timings = RerankTimings(
            validation_ms=(validated - started) * 1000,
            inference_ms=(inferred - validated) * 1000,
            total_ms=(time.perf_counter() - started) * 1000,
        )
        logger.info(
            "Reranked %d candidates to %d (max %d pair tokens, batch %d) in "
            "%.1f ms (inference %.1f)",
            len(candidates),
            len(results),
            max(counts, default=0),
            self._batch_size,
            timings.total_ms,
            timings.inference_ms,
        )
        return RerankResult(
            results=results,
            scored=len(candidates),
            max_pair_tokens=max(counts, default=0),
            timings=timings,
        )
