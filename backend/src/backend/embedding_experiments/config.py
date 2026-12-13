"""Pinned embedding models and the experiment matrix (AFT-010).

Everything here is plain data plus validation: no model library is imported,
so these definitions can be used and tested without downloading weights.
"""

import re
from dataclasses import dataclass
from typing import Literal

InputMode = Literal["raw", "contextual", "normalized"]
TruncationPolicy = Literal["allow", "forbid"]

INPUT_MODES: tuple[InputMode, ...] = ("raw", "contextual", "normalized")
TRUNCATION_POLICIES: tuple[TruncationPolicy, ...] = ("allow", "forbid")
STRATEGIES: tuple[str, ...] = ("recursive", "fixed", "sliding")

DEFAULT_DEVICE = "cpu"
DEFAULT_BATCH_SIZE = 16
NORMALIZE_EMBEDDINGS = True

_REVISION = re.compile(r"^[0-9a-f]{40}$")


class ExperimentConfigError(ValueError):
    """An experiment or model configuration is invalid."""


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


@dataclass(frozen=True, slots=True)
class RunSpec:
    """One encode-and-evaluate run of the matrix."""

    run_id: str
    model: str
    seq_len: int
    input_mode: InputMode
    strategy: str
    truncation: TruncationPolicy
    purpose: str

    @property
    def spec(self) -> ModelSpec:
        return MODELS[self.model]


def validate_run(run: RunSpec) -> list[str]:
    """Reject an invalid run; return warnings for a valid but unusual one.

    Raises:
        ExperimentConfigError: Unknown model, mode, strategy or policy; an
            unpinned revision; or a sequence length the architecture cannot
            take.
    """
    spec = MODELS.get(run.model)
    if spec is None:
        raise ExperimentConfigError(f"{run.run_id}: unknown model {run.model!r}")
    validate_spec(spec)
    if run.input_mode not in INPUT_MODES:
        raise ExperimentConfigError(f"{run.run_id}: unknown input mode")
    if run.strategy not in STRATEGIES:
        raise ExperimentConfigError(f"{run.run_id}: unknown chunking strategy")
    if run.truncation not in TRUNCATION_POLICIES:
        raise ExperimentConfigError(f"{run.run_id}: unknown truncation policy")
    if not 0 < run.seq_len <= spec.max_position_embeddings:
        raise ExperimentConfigError(
            f"{run.run_id}: sequence length {run.seq_len} is outside 1.."
            f"{spec.max_position_embeddings} for {spec.model_id}"
        )
    warnings = []
    if run.seq_len > spec.default_seq_len:
        warnings.append(
            f"sequence length {run.seq_len} exceeds the model's configured "
            f"default of {spec.default_seq_len}; quality beyond it is unverified"
        )
    return warnings


def validate_spec(spec: ModelSpec) -> None:
    if not _REVISION.fullmatch(spec.revision):
        raise ExperimentConfigError(
            f"{spec.model_id}: revision must be a full 40-character commit SHA"
        )
    if spec.dimensions <= 0 or spec.default_seq_len > spec.max_position_embeddings:
        raise ExperimentConfigError(f"{spec.model_id}: inconsistent model spec")


def _run(n, model, seq, mode, strategy, truncation, purpose) -> RunSpec:
    return RunSpec(f"r{n:02d}", model, seq, mode, strategy, truncation, purpose)


# Truncation is "allow" only where the input is known to be able to exceed the
# limit (unnormalized text, or MiniLM at its 256 default); whether it actually
# happened is measured and reported per run. Every other run forbids it and is
# reported as blocked, never silently truncated, if any input is too long.
FULL_MATRIX: tuple[RunSpec, ...] = (
    _run(1, "minilm", 256, "raw", "recursive", "allow", "baseline"),
    _run(2, "minilm", 256, "contextual", "recursive", "allow", "context effect"),
    _run(3, "minilm", 256, "normalized", "recursive", "allow", "normalization effect"),
    _run(4, "minilm", 512, "normalized", "recursive", "forbid", "limit effect"),
    _run(5, "bge-small", 512, "raw", "recursive", "allow", "model, raw"),
    _run(6, "bge-small", 512, "contextual", "recursive", "allow", "model, contextual"),
    _run(
        7,
        "bge-small",
        512,
        "normalized",
        "recursive",
        "forbid",
        "provisional preferred",
    ),
    _run(8, "bge-small", 512, "normalized", "fixed", "forbid", "chunking"),
    _run(9, "bge-small", 512, "normalized", "sliding", "forbid", "chunking"),
    _run(10, "minilm", 512, "normalized", "fixed", "forbid", "chunking, 2nd model"),
    _run(11, "minilm", 512, "normalized", "sliding", "forbid", "chunking, 2nd model"),
)

MATRICES: dict[str, tuple[RunSpec, ...]] = {
    "full": FULL_MATRIX,
    "quick": tuple(r for r in FULL_MATRIX if r.run_id in {"r03", "r04", "r07"}),
}
