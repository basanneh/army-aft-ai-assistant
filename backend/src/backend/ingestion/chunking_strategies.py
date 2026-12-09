"""Character-based chunking strategies (AFT-008): configuration and pure ranges.

Each strategy maps one section's text to ``(start, end)`` ranges of Unicode
code points (``end`` exclusive). A chunk's text is always the exact slice
``text[start:end]``: nothing is stripped, rewritten or deleted here.

* ``fixed``: ``[0, size)``, ``[size, 2*size)``, ...; tiles the text.
* ``sliding``: windows of ``size`` starting every ``size - overlap``
  characters; consecutive windows share exactly ``overlap`` characters; stops
  at the first window that reaches the end.
* ``recursive``: split after each occurrence of the first separator, merge
  adjacent pieces greedily up to ``size``, and recurse with the next separator
  into any piece still too long; after the last separator, split at fixed
  positions. Tiles the text.

Sizes are **characters** (code points), not tokens: ``unit`` exists so a
stored configuration says what its sizes mean, and so a token unit can be
added later without changing the range-based records built on top.

This module has no I/O and imports nothing from the rest of the package, so
the schema validator and the chunker share exactly the same rules.
"""

import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

CHUNKING_RULES_VERSION = "1"
"""Bump when a change to these rules can change output for the same input."""

STRATEGIES: tuple[str, ...] = ("fixed", "sliding", "recursive")
SIZE_UNITS: tuple[str, ...] = ("characters",)

DEFAULT_STRATEGY = "recursive"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_OVERLAP = 0
DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")

MIN_CHUNK_SIZE = 100
MAX_CHUNK_SIZE = 20_000
MAX_SEPARATORS = 8
MAX_SEPARATOR_CHARS = 16

CONFIG_ID_HEX_CHARS = 32
"""128 bits of the SHA-256 of the canonical configuration."""


class ChunkingConfigError(ValueError):
    """The chunking configuration is invalid."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def config_problems(
    strategy: object,
    unit: object,
    chunk_size: object,
    overlap: object,
    separators: object,
) -> list[str]:
    """Every problem with a configuration (empty if valid).

    Shared by ``ChunkingConfig`` and the schema 2.4 validator.
    """
    problems: list[str] = []
    if strategy not in STRATEGIES:
        problems.append(f"strategy must be one of {list(STRATEGIES)}, got {strategy!r}")
    if unit not in SIZE_UNITS:
        problems.append(
            f"unit must be one of {list(SIZE_UNITS)}, got {unit!r} (token-based "
            "sizes are not supported yet)"
        )
    if not _is_int(chunk_size):
        problems.append(f"chunk_size must be an int, got {type(chunk_size).__name__}")
    elif not MIN_CHUNK_SIZE <= chunk_size <= MAX_CHUNK_SIZE:  # type: ignore[operator]
        problems.append(
            f"chunk_size must be {MIN_CHUNK_SIZE}..{MAX_CHUNK_SIZE} characters, "
            f"got {chunk_size}"
        )
    if not _is_int(overlap):
        problems.append(f"overlap must be an int, got {type(overlap).__name__}")
    elif strategy == "sliding" and _is_int(chunk_size):
        limit = chunk_size // 2  # type: ignore[operator]
        if not 1 <= overlap <= limit:  # type: ignore[operator]
            problems.append(
                f"sliding overlap must be 1..chunk_size // 2 ({limit}), got {overlap}"
            )
    elif strategy in ("fixed", "recursive") and overlap != 0:
        problems.append(f"{strategy} chunking requires overlap 0, got {overlap}")
    problems += _separator_problems(strategy, separators)
    return problems


def _separator_problems(strategy: object, separators: object) -> list[str]:
    if not isinstance(separators, tuple | list) or not all(
        isinstance(item, str) for item in separators
    ):
        return ["separators must be a sequence of strings"]
    if strategy != "recursive":
        return [] if not separators else [f"{strategy} chunking takes no separators"]
    problems: list[str] = []
    if not 1 <= len(separators) <= MAX_SEPARATORS:
        problems.append(f"recursive chunking needs 1..{MAX_SEPARATORS} separators")
    if len(set(separators)) != len(separators):
        problems.append("separators must be unique")
    for item in separators[:MAX_SEPARATORS]:
        if not 1 <= len(item) <= MAX_SEPARATOR_CHARS:
            problems.append(f"each separator must be 1..{MAX_SEPARATOR_CHARS} chars")
        elif any("\ud800" <= char <= "\udfff" for char in item):
            problems.append("separators must not contain surrogate code points")
    return problems


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """A validated chunking configuration (raises ``ChunkingConfigError``).

    ``separators=None`` means ``DEFAULT_SEPARATORS`` for ``recursive`` and no
    separators otherwise.
    """

    strategy: str = DEFAULT_STRATEGY
    chunk_size: int = DEFAULT_CHUNK_SIZE
    overlap: int = DEFAULT_OVERLAP
    separators: tuple[str, ...] | None = None
    unit: str = "characters"

    def __post_init__(self) -> None:
        separators = self.separators
        if separators is None:
            separators = DEFAULT_SEPARATORS if self.strategy == "recursive" else ()
        elif isinstance(separators, list):
            separators = tuple(separators)
        object.__setattr__(self, "separators", separators)
        problems = config_problems(
            self.strategy, self.unit, self.chunk_size, self.overlap, separators
        )
        if problems:
            raise ChunkingConfigError("; ".join(problems))

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "unit": self.unit,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "separators": list(self.separators or ()),
        }


def config_id(config: dict[str, Any]) -> str:
    """128-bit hex digest identifying a configuration and the rules version.

    Computed over canonical JSON (sorted keys, no whitespace, ASCII escapes),
    so it does not depend on key order or formatting. Distinct configurations
    get distinct ids unless SHA-256 collides (not impossible, but not a
    practical concern at 128 bits).
    """
    canonical = json.dumps(
        {"rules_version": CHUNKING_RULES_VERSION, **config},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()[:CONFIG_ID_HEX_CHARS]


# ---------------------------------------------------------------------------
# Ranges
# ---------------------------------------------------------------------------


def chunk_ranges(text: str, config: ChunkingConfig) -> Iterator[tuple[int, int]]:
    """The chunk ranges of one section's text, in order (lazily)."""
    if config.strategy == "fixed":
        return fixed_ranges(len(text), config.chunk_size)
    if config.strategy == "sliding":
        return sliding_ranges(len(text), config.chunk_size, config.overlap)
    return recursive_ranges(text, config.chunk_size, config.separators or ())


def fixed_ranges(length: int, size: int) -> Iterator[tuple[int, int]]:
    for start in range(0, length, size):
        yield start, min(start + size, length)


def sliding_ranges(length: int, size: int, overlap: int) -> Iterator[tuple[int, int]]:
    """Windows ``[k*step, min(k*step + size, length))``, ``step = size - overlap``.

    Stops after the first window reaching ``length``. Every window before the
    last is full (``size`` long), so each pair of consecutive windows shares
    exactly ``overlap`` characters; the last window may be shorter.
    """
    step = size - overlap
    start = 0
    while start < length:
        end = min(start + size, length)
        yield start, end
        if end == length:
            return
        start += step


def recursive_ranges(
    text: str, size: int, separators: Sequence[str]
) -> Iterator[tuple[int, int]]:
    """Tiling ranges, each at most ``size`` long, split at separators if possible.

    Lazy and linear per separator level: no list of pieces is built, so a
    text made of millions of separators uses constant extra memory.
    """
    return _recursive(text, 0, len(text), size, tuple(separators), 0)


def _recursive(
    text: str, start: int, end: int, size: int, separators: tuple[str, ...], level: int
) -> Iterator[tuple[int, int]]:
    if end - start <= size:
        if end > start:
            yield start, end
        return
    if level == len(separators):
        for position in range(start, end, size):
            yield position, min(position + size, end)
        return
    current: int | None = None  # start of the range being merged
    current_end = start
    for piece_start, piece_end in _pieces(text, start, end, separators[level]):
        if piece_end - piece_start > size:
            if current is not None:
                yield current, current_end
                current = None
            yield from _recursive(
                text, piece_start, piece_end, size, separators, level + 1
            )
        elif current is None:
            current, current_end = piece_start, piece_end
        elif piece_end - current <= size:
            current_end = piece_end
        else:
            yield current, current_end
            current, current_end = piece_start, piece_end
    if current is not None:
        yield current, current_end


def _pieces(
    text: str, start: int, end: int, separator: str
) -> Iterator[tuple[int, int]]:
    """Pieces of ``text[start:end]``, each ending just after a separator."""
    position = start
    while position < end:
        found = text.find(separator, position, end)
        if found < 0:
            yield position, end
            return
        stop = found + len(separator)
        yield position, stop
        position = stop
