"""Pinned embedding models, offline mode and safe loading (AFT-010, AFT-011).

Moved here from ``backend.embedding_experiments`` so the production service
and the experiments share one definition; the experiment modules re-export
these names unchanged.

Model libraries are imported lazily inside :func:`load_model`, after offline
mode can be applied; importing this module loads no model code.

Supply-chain note: pinned 40-character revisions, ``trust_remote_code=False``,
safetensors-only weights and offline loading reduce what a model download can
do, but do not by themselves make a model trustworthy; the integrity of the
local cache and of the pinned upstream files still matters.
"""

import hashlib
import importlib.metadata
import json
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from backend.embeddings.vectors import ModelSignature

DEFAULT_DEVICE = "cpu"
DEFAULT_BATCH_SIZE = 16
NORMALIZE_EMBEDDINGS = True

_REVISION = re.compile(r"^[0-9a-f]{40}$")


class EmbeddingConfigError(ValueError):
    """A model, experiment or service configuration is invalid."""


class ModelLoadError(RuntimeError):
    """A pinned model could not be loaded (for example, not cached offline)."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """One embedding model, pinned to an exact Hub revision.

    ``license`` and ``license_source`` record what was verified in the model
    card at ``revision``; they are not a legal opinion.
    """

    key: str
    model_id: str
    revision: str
    license: str
    license_source: str
    dimensions: int
    max_position_embeddings: int
    default_seq_len: int
    query_prompt: str
    document_prompt: str


def _card(model_id: str, revision: str) -> str:
    return f"https://huggingface.co/{model_id}/blob/{revision}/README.md"


_MINILM = "sentence-transformers/all-MiniLM-L6-v2"
_MINILM_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_BGE = "BAAI/bge-small-en-v1.5"
_BGE_REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"

MODELS: dict[str, ModelSpec] = {
    "minilm": ModelSpec(
        key="minilm",
        model_id=_MINILM,
        revision=_MINILM_REV,
        license="Apache-2.0",
        license_source=f"{_card(_MINILM, _MINILM_REV)} (front matter: license: apache-2.0)",
        dimensions=384,
        max_position_embeddings=512,
        default_seq_len=256,
        query_prompt="",
        document_prompt="",
    ),
    "bge-small": ModelSpec(
        key="bge-small",
        model_id=_BGE,
        revision=_BGE_REV,
        license="MIT",
        license_source=f"{_card(_BGE, _BGE_REV)} (front matter: license: mit)",
        dimensions=384,
        max_position_embeddings=512,
        default_seq_len=512,
        # The retrieval instruction from the model card, for queries only.
        query_prompt="Represent this sentence for searching relevant passages: ",
        document_prompt="",
    ),
}


def validate_spec(spec: ModelSpec) -> None:
    if not _REVISION.fullmatch(spec.revision):
        raise EmbeddingConfigError(
            f"{spec.model_id}: revision must be a full 40-character commit SHA"
        )
    if spec.dimensions <= 0 or spec.default_seq_len > spec.max_position_embeddings:
        raise EmbeddingConfigError(f"{spec.model_id}: inconsistent model spec")


@dataclass(frozen=True, slots=True)
class ModelDescription:
    """What a loaded model actually is: the inputs to its embedding space.

    Always computed from the live model object (:func:`describe_model`), never
    taken on trust, so a fingerprint cannot describe a model it was not built
    from.
    """

    tokenizer_name: str
    vocab_size: int
    do_lower_case: bool
    max_position_embeddings: int
    dimensions: int
    modules: tuple[str, ...]
    pooling: tuple[tuple[str, Any], ...]
    tokenizer_sha256: str
    truncation_side: str
    padding_side: str

    def differences(self, other: "ModelDescription") -> list[str]:
        """Names of the fields that differ from ``other``."""
        return [
            name
            for name in self.__dataclass_fields__
            if getattr(self, name) != getattr(other, name)
        ]


# Top-level keys of a serialized tokenizer that hold runtime state, not the
# definition: sentence-transformers' encode path (through transformers'
# set_truncation_and_padding) overwrites them on every call.
_TRANSIENT_TOKENIZER_STATE = ("truncation", "padding")


def tokenizer_definition_sha256(serialized: str) -> str:
    """SHA-256 of a tokenizer's canonical definition.

    ``serialized`` is the backend tokenizer's JSON (``to_str()``). It is parsed
    into a copy (the live tokenizer is never changed), its top-level runtime
    ``truncation`` and ``padding`` state is removed, and it is re-serialized
    with sorted keys and compact separators. Everything else is hashed: the
    model and vocabulary, normalizer, pre-tokenizer, post-processor (special
    tokens), added tokens and decoder. So the hash is the same before and
    after the tokenizer is used, and changes when the tokenization does.

    Raises:
        EmbeddingConfigError: ``serialized`` is not a JSON object.
    """
    try:
        definition = json.loads(serialized)
    except ValueError:
        definition = None
    if not isinstance(definition, dict):
        raise EmbeddingConfigError("the tokenizer definition is not a JSON object")
    for key in _TRANSIENT_TOKENIZER_STATE:
        definition.pop(key, None)
    canonical = json.dumps(
        definition, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _qualified(obj: Any) -> str:
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def describe_model(model: Any, *, hash_tokenizer: bool = True) -> ModelDescription:
    """Describe a sentence-transformers model from the object itself.

    ``hash_tokenizer=False`` skips serializing and hashing the tokenizer (the
    one non-trivial cost) and leaves ``tokenizer_sha256`` empty; used for the
    cheap re-check before every encode.
    """
    transformer = model[0]
    tokenizer = model.tokenizer
    pooling = next(
        (m.get_config_dict() for m in model if type(m).__name__ == "Pooling"), {}
    )
    backend = getattr(tokenizer, "backend_tokenizer", None)
    tokenizer_sha256 = (
        tokenizer_definition_sha256(backend.to_str())
        if hash_tokenizer and backend is not None
        else ""
    )
    return ModelDescription(
        tokenizer_name=type(tokenizer).__name__,
        vocab_size=len(tokenizer),
        do_lower_case=bool(getattr(transformer, "do_lower_case", False)),
        max_position_embeddings=int(
            transformer.auto_model.config.max_position_embeddings
        ),
        dimensions=int(model.get_embedding_dimension()),
        modules=tuple(_qualified(m) for m in model),
        pooling=tuple(sorted(pooling.items())),
        tokenizer_sha256=tokenizer_sha256,
        truncation_side=str(tokenizer.truncation_side),
        padding_side=str(tokenizer.padding_side),
    )


@dataclass(slots=True)
class LoadedModel:
    """A loaded encoder and what was verified about it.

    The fields after ``load_seconds`` describe the embedding space (AFT-011);
    they default to empty so code that builds a ``LoadedModel`` by hand (the
    AFT-010 tests) keeps working. The production service never trusts them:
    it describes the live model itself and refuses a ``LoadedModel`` whose
    recorded description differs.
    """

    spec: ModelSpec
    model: Any  # encode_document / encode_query / max_seq_length / tokenizer
    tokenizer_name: str
    vocab_size: int
    do_lower_case: bool
    max_position_embeddings: int
    dimensions: int
    load_seconds: float
    modules: tuple[str, ...] = ()
    pooling: dict[str, Any] = field(default_factory=dict)
    tokenizer_sha256: str = ""
    truncation_side: str = ""
    padding_side: str = ""

    def description(self) -> ModelDescription:
        """The description recorded in this ``LoadedModel``."""
        return ModelDescription(
            tokenizer_name=self.tokenizer_name,
            vocab_size=self.vocab_size,
            do_lower_case=self.do_lower_case,
            max_position_embeddings=self.max_position_embeddings,
            dimensions=self.dimensions,
            modules=tuple(self.modules),
            pooling=tuple(sorted(self.pooling.items())),
            tokenizer_sha256=self.tokenizer_sha256,
            truncation_side=self.truncation_side,
            padding_side=self.padding_side,
        )

    def signature(
        self, seq_len: int, *, normalize_embeddings: bool = NORMALIZE_EMBEDDINGS
    ) -> ModelSignature:
        return ModelSignature(
            model_id=self.spec.model_id,
            revision=self.spec.revision,
            seq_len=seq_len,
            tokenizer=self.tokenizer_name,
            do_lower_case=self.do_lower_case,
            query_prompt=self.spec.query_prompt,
            document_prompt=self.spec.document_prompt,
            normalize_embeddings=normalize_embeddings,
            dimensions=self.dimensions,
            dtype="float32",
        )


def apply_offline_mode() -> None:
    """Forbid Hub network access; must run before any Hugging Face import.

    The check runs before anything is written, so a rejected call leaves
    ``os.environ`` exactly as it was (subprocesses started later, such as a
    model download, are not forced offline by a failed request).

    Raises:
        RuntimeError: huggingface_hub was already imported in online mode,
            so setting the variables now would have no effect.
    """
    if "huggingface_hub" in sys.modules:
        from huggingface_hub import constants

        if not constants.HF_HUB_OFFLINE:
            raise RuntimeError(
                "offline mode requested after huggingface_hub was imported online"
            )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def offline_mode_active() -> bool:
    """Whether Hugging Face offline mode is already in effect in this process.

    Offline mode is process-wide: huggingface_hub reads ``HF_HUB_OFFLINE``
    when it is first imported, so once set it cannot be turned off again.
    """
    if "huggingface_hub" in sys.modules:
        from huggingface_hub import constants

        return bool(constants.HF_HUB_OFFLINE)
    value = os.environ.get("HF_HUB_OFFLINE", "")
    return value.strip().upper() in {"1", "ON", "YES", "TRUE"}


def check_architecture(spec: ModelSpec, max_positions: int, dimensions: int) -> None:
    """The loaded model must match its pinned spec.

    Raises:
        EmbeddingConfigError: Dimension or position limit differs.
    """
    if dimensions != spec.dimensions or max_positions != spec.max_position_embeddings:
        raise EmbeddingConfigError(
            f"{spec.model_id}@{spec.revision[:12]}: loaded model has "
            f"{dimensions} dimensions and {max_positions} positions; expected "
            f"{spec.dimensions} and {spec.max_position_embeddings}"
        )


def load_model(spec: ModelSpec, *, offline: bool) -> LoadedModel:
    """Load a pinned model on CPU: no remote code, safetensors weights only.

    With ``offline`` the model must already be in the local Hugging Face
    cache (``local_files_only``); nothing is downloaded.
    """
    validate_spec(spec)
    start = time.perf_counter()
    from sentence_transformers import SentenceTransformer  # lazy: heavy import

    model = SentenceTransformer(
        spec.model_id,
        revision=spec.revision,
        device=DEFAULT_DEVICE,
        trust_remote_code=False,
        local_files_only=offline,
        model_kwargs={"use_safetensors": True},
    )
    seconds = time.perf_counter() - start
    described = describe_model(model)
    check_architecture(spec, described.max_position_embeddings, described.dimensions)
    return LoadedModel(
        spec=spec,
        model=model,
        tokenizer_name=described.tokenizer_name,
        vocab_size=described.vocab_size,
        do_lower_case=described.do_lower_case,
        max_position_embeddings=described.max_position_embeddings,
        dimensions=described.dimensions,
        load_seconds=seconds,
        modules=described.modules,
        pooling=dict(described.pooling),
        tokenizer_sha256=described.tokenizer_sha256,
        truncation_side=described.truncation_side,
        padding_side=described.padding_side,
    )


ModelLoader = Callable[..., LoadedModel]

LIBRARIES = (
    "sentence-transformers",
    "torch",
    "transformers",
    "tokenizers",
    "huggingface-hub",
    "safetensors",
    "numpy",
)


def library_versions() -> dict[str, str | None]:
    """Installed versions of the embedding libraries (provenance, not identity)."""
    versions: dict[str, str | None] = {}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions
