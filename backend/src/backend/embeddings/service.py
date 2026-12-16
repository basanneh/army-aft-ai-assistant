"""Production embedding service (AFT-011).

One :class:`EmbeddingService` holds one loaded, pinned model and reuses it
for every call. Each call:

1. validates every input before the model runs: type, empty or whitespace,
   a character guard, and the exact token count with special tokens and the
   prompt, never truncated; anything over the sequence limit is rejected, so
   inference can never truncate silently;
2. makes one native sentence-transformers batch call with the prompt passed
   explicitly (documents ``""``, queries the model's instruction), so the
   query instruction is applied exactly once and a model's own default
   prompts can never be added;
3. validates the output: float32, shape, finite, unit norm (zero vectors
   fail), in input order.

Two document paths:

* :meth:`EmbeddingService.embed_chunks` is the canonical path for contextual
  chunks (AFT-013 must use it): it verifies each chunk and applies the
  ``contextual-embedding-text`` normalization-v1 contract recorded in the
  embedding space.
* :meth:`EmbeddingService.embed_documents` / :meth:`embed_document` encode text
  the caller has **already prepared**. Vectors from raw or differently
  prepared text are not in the recorded space and must not be stored with
  its fingerprint.

Logs and errors contain model ids, indexes and counts, never input text.
"""

import dataclasses
import logging
import time
from collections.abc import Sequence
from typing import Any, Literal, Self

import numpy as np

from backend.embeddings.inputs import (
    DOCUMENT_INPUT,
    NORMALIZATION_VERSION,
    EmbeddingInputError,
    count_tokens,
    document_input,
)
from backend.embeddings.models import (
    DEFAULT_BATCH_SIZE,
    MODELS,
    NORMALIZE_EMBEDDINGS,
    EmbeddingConfigError,
    LoadedModel,
    ModelDescription,
    ModelLoader,
    ModelLoadError,
    ModelSpec,
    apply_offline_mode,
    describe_model,
    load_model,
    offline_mode_active,
    validate_spec,
)
from backend.embeddings.vectors import (
    EmbeddingSpace,
    EmbeddingValidationError,
    validate_vectors,
)
from backend.ingestion.contextual import ContextualChunk

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "bge-small"
MAX_BATCH_SIZE = 256
MAX_INPUT_CHARS = 20_000
"""Checked before tokenizing, so a huge string cannot tie up the tokenizer.
Real inputs are far shorter: a chunk is at most about 1000 characters plus
its context, and anything near the limit is rejected by the token budget."""

_PROBE_WORD = "word"

InputKind = Literal["document", "query"]


class InputTooLongError(EmbeddingInputError):
    """An input exceeds the character guard or the token budget."""

    def __init__(self, index: int, size: int, limit: int, unit: str) -> None:
        super().__init__(f"input {index} has {size} {unit}; the limit is {limit}")
        self.index = index
        self.size = size
        self.limit = limit
        self.unit = unit


def _check_int(name: str, value: Any, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise EmbeddingConfigError(
            f"{name} must be an integer in {low}..{high}, not {value!r}"
        )
    return value


def _resolve_seq_len(spec: ModelSpec, seq_len: int | None) -> int:
    """``None`` means the model's own configured limit, never one shared value."""
    if seq_len is None:
        return spec.default_seq_len
    return _check_int("seq_len", seq_len, 1, spec.max_position_embeddings)


def _check_string(index: int, text: Any) -> None:
    """Type and character guard, before any tokenizer runs on ``text``."""
    if not isinstance(text, str):
        raise TypeError(f"input {index} must be str, not {type(text).__name__}")
    if len(text) > MAX_INPUT_CHARS:
        raise InputTooLongError(index, len(text), MAX_INPUT_CHARS, "characters")


_TOKENIZER_SIDES = frozenset({"left", "right"})


def _check_description(spec_id: str, live: ModelDescription) -> None:
    missing = [
        name
        for name in ("modules", "pooling", "tokenizer_sha256")
        if not getattr(live, name)
    ]
    missing += [
        name
        for name in ("truncation_side", "padding_side")
        if getattr(live, name) not in _TOKENIZER_SIDES
    ]
    if missing:
        raise EmbeddingConfigError(
            f"{spec_id}: the model does not describe a valid {', '.join(missing)} "
            "(sides must be 'left' or 'right'); its embedding space cannot be "
            "identified"
        )


def _space(
    spec: ModelSpec, live: ModelDescription, seq_len: int, similarity: str
) -> EmbeddingSpace:
    return EmbeddingSpace(
        model_id=spec.model_id,
        revision=spec.revision,
        modules=live.modules,
        pooling=live.pooling,
        dimensions=live.dimensions,
        dtype="float32",
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
        similarity=similarity,
        seq_len=seq_len,
        truncation="forbidden",
        max_position_embeddings=live.max_position_embeddings,
        tokenizer=live.tokenizer_name,
        tokenizer_sha256=live.tokenizer_sha256,
        vocab_size=live.vocab_size,
        do_lower_case=live.do_lower_case,
        truncation_side=live.truncation_side,
        padding_side=live.padding_side,
        query_prompt=spec.query_prompt,
        document_prompt=spec.document_prompt,
        document_input=DOCUMENT_INPUT,
        normalization_version=NORMALIZATION_VERSION,
    )


def _load_message(model_id: str, revision: str, offline: bool, error: Exception) -> str:
    # Only the exception type: underlying messages can contain cache paths,
    # URLs or tokens.
    where = f"{model_id}@{revision[:12]}"
    if offline:
        return (
            f"cannot load {where} offline ({type(error).__name__}). It must "
            "already be in the local Hugging Face cache (HF_HOME): download "
            "it once with network access as described in the README "
            "('Embedding Service'), then retry."
        )
    return (
        f"cannot load {where} ({type(error).__name__}); check network access "
        "and the Hugging Face cache, or use offline mode with a cached model."
    )


class EmbeddingService:
    """Embeds documents and queries with one pinned, reused model.

    Construct with :meth:`load`. The service takes ownership of the model:
    it sets the sequence limit once (only if construction succeeds), builds
    the embedding space from the live model, and refuses to encode if the
    limit or any other recorded setting (tokenizer sides, lower-casing,
    modules, pooling, dimensions) changes afterwards. Do not share one
    ``LoadedModel`` between services or with other code that changes it.
    """

    def __init__(
        self,
        loaded: LoadedModel,
        *,
        seq_len: int | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        spec = loaded.spec
        validate_spec(spec)
        seq_len = _resolve_seq_len(spec, seq_len)
        _check_int("batch_size", batch_size, 1, MAX_BATCH_SIZE)
        model = loaded.model
        live = describe_model(model)  # never trust the recorded description
        _check_description(spec.model_id, live)
        differences = live.differences(loaded.description())
        if differences:
            raise EmbeddingConfigError(
                f"{spec.model_id}: the LoadedModel description does not match "
                f"its model ({', '.join(differences)}); load it with load_model"
            )
        if (
            live.dimensions != spec.dimensions
            or live.max_position_embeddings != spec.max_position_embeddings
        ):
            raise EmbeddingConfigError(
                f"{spec.model_id}: model has {live.dimensions} dimensions and "
                f"{live.max_position_embeddings} positions; expected "
                f"{spec.dimensions} and {spec.max_position_embeddings}"
            )
        similarity = getattr(model, "similarity_fn_name", None) or "cosine"
        if similarity != "cosine":
            raise EmbeddingConfigError(
                f"{spec.model_id}: similarity {similarity!r} is not cosine"
            )
        self._model = model
        self._tokenizer = model.tokenizer
        self._spec = spec
        self._batch_size = batch_size
        self._description = live
        self._space = _space(spec, live, seq_len, similarity)
        self._fingerprint = self._space.fingerprint
        previous = model.max_seq_length
        model.max_seq_length = seq_len
        try:
            self._check_token_budget()
        except BaseException:
            model.max_seq_length = previous  # a failed service changes nothing
            raise
        if seq_len > spec.default_seq_len:
            logger.warning(
                "%s: sequence length %d exceeds the model's configured default "
                "of %d; quality beyond it is unverified",
                spec.model_id,
                seq_len,
                spec.default_seq_len,
            )

    @classmethod
    def load(
        cls,
        model: str = DEFAULT_MODEL,
        *,
        seq_len: int | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        offline: bool = True,
        loader: ModelLoader = load_model,
    ) -> Self:
        """Load a pinned model once and return a service that reuses it.

        ``seq_len`` defaults to the model's configured limit (BGE Small 512,
        MiniLM 256). A longer limit, up to the model's position embeddings,
        must be passed explicitly (AFT-010 run r04 used MiniLM at 512); it
        is logged as a warning and recorded in the embedding space.

        With ``offline`` (the default) Hugging Face network access is
        disabled before any of its libraries is imported, and the model must
        already be cached locally; nothing is downloaded.

        Raises:
            EmbeddingConfigError: Unknown model, invalid settings, offline
                mode requested after the Hub was imported online, or online
                loading requested when offline mode is already active (it is
                process-wide and cannot be turned off).
            ModelLoadError: The model could not be loaded (actionable message).
        """
        spec = MODELS.get(model)
        if spec is None:
            raise EmbeddingConfigError(
                f"unknown model {model!r}; choose one of {sorted(MODELS)}"
            )
        seq_len = _resolve_seq_len(spec, seq_len)
        _check_int("batch_size", batch_size, 1, MAX_BATCH_SIZE)
        if not offline and offline_mode_active():
            raise EmbeddingConfigError(
                "online loading was requested, but Hugging Face offline mode is "
                "already active in this process (HF_HUB_OFFLINE) and cannot be "
                "turned off; download the model in a separate process without "
                "HF_HUB_OFFLINE, as described in the README"
            )
        if offline:
            try:
                apply_offline_mode()
            except RuntimeError as error:
                raise EmbeddingConfigError(
                    f"{error}; enable offline mode before anything imports "
                    "Hugging Face libraries (set HF_HUB_OFFLINE=1)"
                ) from None
        start = time.perf_counter()
        try:
            loaded = loader(spec, offline=offline)
        except EmbeddingConfigError:
            raise
        except Exception as error:  # library errors vary; see _load_message
            raise ModelLoadError(
                _load_message(spec.model_id, spec.revision, offline, error)
            ) from None
        logger.info(
            "Loaded %s@%s in %.2f s (offline=%s)",
            spec.model_id,
            spec.revision[:12],
            time.perf_counter() - start,
            offline,
        )
        return cls(loaded, seq_len=seq_len, batch_size=batch_size)

    # --- identity -----------------------------------------------------------

    @property
    def space(self) -> EmbeddingSpace:
        return self._space

    @property
    def fingerprint(self) -> str:
        """SHA-256 identity of the embedding space; store it with every vector."""
        return self._fingerprint

    @property
    def dimensions(self) -> int:
        return self._space.dimensions

    @property
    def seq_len(self) -> int:
        return self._space.seq_len

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def model_key(self) -> str:
        return self._spec.key

    # --- validation ---------------------------------------------------------

    def _prompt(self, kind: InputKind) -> str:
        if kind == "document":
            return self._spec.document_prompt
        if kind == "query":
            return self._spec.query_prompt
        raise ValueError(f"kind must be 'document' or 'query', not {kind!r}")

    def _check_texts(self, texts: Sequence[Any], prompt: str) -> None:
        for index, text in enumerate(texts):
            _check_string(index, text)
            if not text.strip():
                raise EmbeddingInputError(f"input {index} is empty or whitespace only")
        counts = count_tokens(self._tokenizer, [prompt + t for t in texts])
        for index, tokens in enumerate(counts):
            if tokens > self.seq_len:
                raise InputTooLongError(index, tokens, self.seq_len, "tokens")

    def _check_unchanged(self) -> None:
        """Refuse to encode if the model no longer matches the recorded space.

        Re-describes the live model without re-hashing the tokenizer (the one
        costly step), and requires the model's tokenizer to be the very
        object the service counts tokens with: a replacement with the same
        class, vocabulary size and sides is still refused. An identity check
        cannot see changes made *inside* that tokenizer object; the service
        relies on owning the model (see the class docstring) for those.
        """
        changed = []
        if self._model.tokenizer is not self._tokenizer:
            changed.append("tokenizer")
        if self._model.max_seq_length != self.seq_len:
            changed.append("max_seq_length")
        now = describe_model(self._model, hash_tokenizer=False)
        recorded = dataclasses.replace(self._description, tokenizer_sha256="")
        changed += now.differences(recorded)
        if changed:
            raise EmbeddingConfigError(
                f"the model changed after the service was created "
                f"({', '.join(changed)}); its vectors would not match the "
                "recorded embedding space. Create a new service."
            )

    def _inference_tokens(self, text: str, prompt: str) -> int:
        features = self._model.preprocess([text], prompt=prompt)
        return int(features["input_ids"].shape[-1])

    def _check_token_budget(self) -> None:
        """The token budget must agree with the encoder's own tokenization.

        For each prompt, a short probe must tokenize to the same length as
        the counter reports (same special tokens, prompt counted once). Then a
        probe of exactly ``seq_len`` tokens, the largest input validation
        accepts, must reach the encoder whole: so an accepted input is never
        truncated.
        """
        for kind in ("document", "query"):
            prompt = self._prompt(kind)
            counted = count_tokens(self._tokenizer, [prompt + _PROBE_WORD])[0]
            if counted > self.seq_len:
                with_prompt = "the query prompt, " if prompt else "no prompt, "
                raise EmbeddingConfigError(
                    f"seq_len {self.seq_len} is too small: the smallest {kind} "
                    f"input (special tokens, {with_prompt}and one word of "
                    f"content) needs {counted} tokens"
                )
            if self._inference_tokens(_PROBE_WORD, prompt) != counted:
                raise EmbeddingConfigError(
                    "the token counter and the encoder tokenize differently; "
                    "token-budget validation would be wrong"
                )
        one, two = count_tokens(
            self._tokenizer, [_PROBE_WORD, f"{_PROBE_WORD} {_PROBE_WORD}"]
        )
        if two != one + 1:
            raise EmbeddingConfigError(
                "cannot build a token-budget probe for this tokenizer"
            )
        words = self.seq_len - (one - 1)  # one - 1 = special tokens
        probe = " ".join([_PROBE_WORD] * words)
        if count_tokens(self._tokenizer, [probe])[0] != self.seq_len or (
            self._inference_tokens(probe, self._spec.document_prompt) != self.seq_len
        ):
            raise EmbeddingConfigError(
                "the encoder truncates below seq_len; token-budget validation "
                "would be wrong"
            )

    def count_tokens(self, text: str, *, kind: InputKind = "document") -> int:
        """Tokens the model will see for ``text``: special tokens and the
        prompt for ``kind`` included, never truncated.

        The result may exceed :attr:`seq_len` (counting is how callers find
        that out), but text over ``MAX_INPUT_CHARS`` characters is rejected
        before the tokenizer runs.

        Raises:
            TypeError: ``text`` is not a string.
            InputTooLongError: ``text`` exceeds the character guard.
        """
        prompt = self._prompt(kind)
        _check_string(0, text)
        self._check_unchanged()
        return count_tokens(self._tokenizer, [prompt + text])[0]

    # --- encoding -----------------------------------------------------------

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode **already prepared** document texts in one native batch call.

        Low-level: the service cannot check how ``texts`` were prepared.
        Vectors may be stored under :attr:`fingerprint` only if every text is
        the output of :func:`~backend.embeddings.inputs.document_input`, which
        is what :meth:`embed_chunks` guarantees; anything else (raw chunk text,
        a different normalization) is outside the recorded space. Use this for
        ad-hoc encoding, tests and experiments, never to fill an index.

        Returns a ``(len(texts), dimensions)`` float32 array in input order;
        an empty sequence returns ``(0, dimensions)`` without calling the
        model. For contextual chunks use :meth:`embed_chunks`.

        Raises:
            TypeError: ``texts`` is a single string or holds a non-string.
            EmbeddingInputError: An empty or over-long input (by index).
            EmbeddingValidationError: The model returned invalid vectors.
        """
        if isinstance(texts, str | bytes) or not isinstance(texts, Sequence):
            raise TypeError("texts must be a sequence of strings, not a single string")
        texts = list(texts)
        if not texts:
            return np.empty((0, self.dimensions), dtype=np.float32)
        prompt = self._spec.document_prompt
        self._check_unchanged()
        self._check_texts(texts, prompt)
        vectors = self._model.encode_document(
            texts,
            prompt=prompt,
            batch_size=self._batch_size,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        logger.debug("Embedded %d documents", len(texts))
        return validate_vectors(vectors, len(texts), self.dimensions)

    def embed_document(self, text: str) -> np.ndarray:
        """Encode one **already prepared** document text; returns ``(dimensions,)``."""
        if not isinstance(text, str):
            raise TypeError(f"input must be str, not {type(text).__name__}")
        return self.embed_documents([text])[0]

    def embed_chunks(self, chunks: Sequence[ContextualChunk]) -> np.ndarray:
        """Encode contextual chunks with the recorded input contract.

        The canonical production path: each chunk is verified and prepared by
        :func:`~backend.embeddings.inputs.document_input` (contextual
        embedding text, normalization version 1), then all are encoded in
        one batch call. Row ``i`` belongs to ``chunks[i]``.

        Chunks are never skipped. A chunk whose prepared input is empty or
        whitespace only (a ``whitespace_only`` chunk without context) is
        rejected, naming its index and id, and nothing is encoded: callers
        must remove ineligible chunks first. Which chunks are eligible for
        the corpus is decided in AFT-013 and AFT-015.
        """
        if isinstance(chunks, str | bytes) or not isinstance(chunks, Sequence):
            raise TypeError("chunks must be a sequence of ContextualChunk")
        prepared = []
        for index, chunk in enumerate(chunks):
            text = document_input(chunk)
            if not text.strip():
                raise EmbeddingInputError(
                    f"chunk {index} ({chunk.chunk_id}) has an empty or "
                    "whitespace-only embedding input; remove ineligible chunks "
                    "(such as whitespace_only ones without context) before "
                    "embed_chunks"
                )
            prepared.append(text)
        return self.embed_documents(prepared)

    def embed_query(self, text: str) -> np.ndarray:
        """Encode one search query; returns ``(dimensions,)``.

        The model's query instruction is added exactly once, by the encoder;
        pass the bare query. A query that already starts with the
        instruction is rejected.
        """
        if not isinstance(text, str):
            raise TypeError(f"input must be str, not {type(text).__name__}")
        prompt = self._spec.query_prompt
        if prompt and text.lstrip().casefold().startswith(prompt.strip().casefold()):
            raise EmbeddingInputError(
                "the query already starts with the model's query instruction; "
                "pass the bare query"
            )
        self._check_unchanged()
        self._check_texts([text], prompt)
        vector = self._model.encode_query(
            text,
            prompt=prompt,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        if not isinstance(vector, np.ndarray) or vector.ndim != 1:
            raise EmbeddingValidationError("a query embedding must be a 1-D array")
        validate_vectors(vector.reshape(1, -1), 1, self.dimensions)
        logger.debug("Embedded 1 query")
        return vector
