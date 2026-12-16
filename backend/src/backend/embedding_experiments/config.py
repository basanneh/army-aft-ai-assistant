"""The experiment matrix (AFT-010), and the pinned models it runs.

The model specs are defined in ``backend.embeddings.models`` (shared with the
production service since AFT-011) and re-exported here. Everything here is
plain data plus validation: no model library is imported, so these
definitions can be used and tested without downloading weights. Importing it
imports ``backend.embeddings`` and therefore NumPy (``embeddings`` or ``dev``
group).
"""

from dataclasses import dataclass
from typing import Literal

from backend.embeddings.models import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DEVICE,
    MODELS,
    NORMALIZE_EMBEDDINGS,
    EmbeddingConfigError,
    ModelSpec,
    validate_spec,
)

InputMode = Literal["raw", "contextual", "normalized"]
TruncationPolicy = Literal["allow", "forbid"]

INPUT_MODES: tuple[InputMode, ...] = ("raw", "contextual", "normalized")
TRUNCATION_POLICIES: tuple[TruncationPolicy, ...] = ("allow", "forbid")
STRATEGIES: tuple[str, ...] = ("recursive", "fixed", "sliding")

__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_DEVICE",
    "FULL_MATRIX",
    "INPUT_MODES",
    "MATRICES",
    "MODELS",
    "NORMALIZE_EMBEDDINGS",
    "STRATEGIES",
    "TRUNCATION_POLICIES",
    "ExperimentConfigError",
    "InputMode",
    "ModelSpec",
    "RunSpec",
    "TruncationPolicy",
    "validate_run",
    "validate_spec",
]

# Shared with the production service (AFT-011): defined in
# backend.embeddings.models and re-exported here unchanged.
ExperimentConfigError = EmbeddingConfigError
"""An experiment or model configuration is invalid (same class as
``EmbeddingConfigError``)."""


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
