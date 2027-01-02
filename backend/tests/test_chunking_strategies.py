"""Unit tests for chunking configuration and pure range strategies (AFT-008)."""

import itertools
from collections.abc import Callable

import pytest
from cpu_time import fastest, fastest_normal

from backend.ingestion.chunking_strategies import (
    CONFIG_ID_HEX_CHARS,
    DEFAULT_SEPARATORS,
    MAX_CHUNK_SIZE,
    MIN_CHUNK_SIZE,
    ChunkingConfig,
    ChunkingConfigError,
    chunk_ranges,
    config_id,
    fixed_ranges,
    recursive_ranges,
    sliding_ranges,
)

pytestmark = pytest.mark.unit


def assert_tiles(ranges: list[tuple[int, int]], length: int, size: int) -> None:
    """Contiguous, non-empty, at most ``size`` long, covering ``[0, length)``."""
    if not ranges:
        assert length == 0
        return
    assert [start for start, _ in ranges] == [0] + [end for _, end in ranges[:-1]]
    assert (ranges[-1][1] if ranges else 0) == length
    assert all(0 < end - start <= size for start, end in ranges)


# ---------------------------------------------------------------------------
# Fixed and sliding windows
# ---------------------------------------------------------------------------


def test_fixed_ranges_tile_exactly() -> None:
    for length, size in itertools.product(range(41), range(1, 8)):
        ranges = list(fixed_ranges(length, size))
        assert_tiles(ranges, length, size)
        assert all(end - start == size for start, end in ranges[:-1])


def test_sliding_windows_share_exactly_the_overlap() -> None:
    cases = [(n, size, overlap) for n in range(41) for size in range(2, 9)
             for overlap in range(1, size // 2 + 1)]  # fmt: skip
    for length, size, overlap in cases:
        ranges = list(sliding_ranges(length, size, overlap))
        if length == 0:
            assert ranges == []
            continue
        starts = [start for start, _ in ranges]
        assert starts == [k * (size - overlap) for k in range(len(ranges))]
        assert ranges[-1][1] == length  # covers the end...
        assert all(end < length for _, end in ranges[:-1])  # ...first to reach it
        assert all(end - start == size for start, end in ranges[:-1])  # full
        for (_, previous_end), (start, _) in itertools.pairwise(ranges):
            assert previous_end - start == overlap  # exactly, last pair included
        covered = set().union(*(range(start, end) for start, end in ranges))
        assert covered == set(range(length))


@pytest.mark.parametrize("strategy", ["fixed", "sliding", "recursive"])
@pytest.mark.parametrize("length", [0, 1, 99, 100, 101, 200, 201])
def test_exact_size_boundaries(strategy: str, length: int) -> None:
    overlap = 10 if strategy == "sliding" else 0
    config = ChunkingConfig(strategy, chunk_size=100, overlap=overlap)
    ranges = list(chunk_ranges("x" * length, config))
    if length == 0:
        assert ranges == []
    elif length <= 100:
        assert ranges == [(0, length)]
    else:
        step = 90 if strategy == "sliding" else 100
        assert all(end - start <= 100 for start, end in ranges)
        assert ranges[-1][1] == length
        assert len(ranges) == 1 + -(-(length - 100) // step)  # 1 + ceil


# ---------------------------------------------------------------------------
# Recursive splitting
# ---------------------------------------------------------------------------


SEPARATORS = ("\n\n", "\n", ". ", " ")


@pytest.mark.parametrize(
    ("text", "size", "expected"),
    [
        # Paragraphs: the separator stays with the preceding piece; greedy merge.
        ("aaaa\n\nbbbb\n\ncccc", 10, ["aaaa\n\n", "bbbb\n\ncccc"]),
        # A paragraph too long falls back to lines. Ranges from a recursion are
        # never merged with the next piece, so a short tail can remain.
        ("aaaa\nbbbb\ncccc\n\ndd", 10, ["aaaa\nbbbb\n", "cccc\n\n", "dd"]),
        # A line too long falls back to sentences, then words.
        ("Aa. Bb. Cc. Dd.", 8, ["Aa. Bb. ", "Cc. Dd."]),
        ("aaa bbb ccc ddd", 8, ["aaa bbb ", "ccc ddd"]),
        # No separator at all: hard split at fixed positions.
        ("abcdefghij", 4, ["abcd", "efgh", "ij"]),
        # Separators at the start and runs of separators keep every character.
        ("\n\n\n\nabc", 3, ["\n\n", "\n\n", "abc"]),
        ("ab", 4, ["ab"]),
    ],
)
def test_recursive_fallback(text: str, size: int, expected: list[str]) -> None:
    ranges = list(recursive_ranges(text, size, SEPARATORS))
    assert [text[start:end] for start, end in ranges] == expected
    assert_tiles(ranges, len(text), size)


def test_separator_longer_than_the_text_is_ignored() -> None:
    ranges = list(recursive_ranges("abcdef", 4, ("<<<<<<<<",)))
    assert ranges == [(0, 4), (4, 6)]


@pytest.mark.parametrize("size", range(1, 7))
def test_recursive_ranges_always_tile(size: int) -> None:
    # Every string over a small alphabet of separator characters, up to length 7.
    for length in range(8):
        for letters in itertools.product("a \n.", repeat=length):
            text = "".join(letters)
            ranges = list(recursive_ranges(text, size, SEPARATORS))
            assert_tiles(ranges, len(text), size)


@pytest.mark.parametrize("strategy", ["fixed", "sliding", "recursive"])
def test_unicode_offsets_are_code_points(strategy: str) -> None:
    text = ("Café e\u0301 👍🏽 中文 עברית \ufffd " * 40).strip()
    overlap = 25 if strategy == "sliding" else 0
    config = ChunkingConfig(strategy, chunk_size=100, overlap=overlap)
    ranges = list(chunk_ranges(text, config))
    pieces = [text[start:end] for start, end in ranges]
    assert all(len(piece) <= 100 for piece in pieces)
    rebuilt = pieces[0] + "".join(
        piece[previous_end - start :]
        for (_, previous_end), (start, _), piece in zip(
            ranges, ranges[1:], pieces[1:], strict=False
        )
    )
    assert rebuilt == text


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_defaults() -> None:
    config = ChunkingConfig()
    assert (config.strategy, config.chunk_size, config.overlap, config.unit) == (
        "recursive", 1000, 0, "characters")  # fmt: skip
    assert config.separators == DEFAULT_SEPARATORS
    assert ChunkingConfig("fixed").separators == ()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"strategy": "semantic"}, "strategy must be one of"),
        ({"unit": "tokens"}, "token-based sizes are not supported"),
        ({"chunk_size": 0}, "chunk_size must be"),
        ({"chunk_size": -5}, "chunk_size must be"),
        ({"chunk_size": MIN_CHUNK_SIZE - 1}, "chunk_size must be"),
        ({"chunk_size": MAX_CHUNK_SIZE + 1}, "chunk_size must be"),
        ({"chunk_size": 500.0}, "chunk_size must be an int"),
        ({"chunk_size": True}, "chunk_size must be an int"),
        ({"chunk_size": "500"}, "chunk_size must be an int"),
        ({"overlap": 1}, "recursive chunking requires overlap 0"),
        ({"strategy": "fixed", "overlap": 5}, "fixed chunking requires overlap 0"),
        ({"strategy": "sliding"}, "sliding overlap must be 1..chunk_size // 2"),
        ({"strategy": "sliding", "overlap": 501}, "sliding overlap must be"),
        ({"strategy": "sliding", "overlap": -1}, "sliding overlap must be"),
        ({"strategy": "sliding", "overlap": 1.5}, "overlap must be an int"),
        ({"separators": ()}, "needs 1..8 separators"),
        ({"separators": ("a",) * 9}, "needs 1..8 separators"),
        ({"separators": ("\n", "\n")}, "separators must be unique"),
        ({"separators": ("",)}, "each separator must be 1..16 chars"),
        ({"separators": ("x" * 17,)}, "each separator must be 1..16 chars"),
        ({"separators": ("\ud800",)}, "surrogate"),
        ({"separators": "\n"}, "sequence of strings"),
        ({"separators": (1,)}, "sequence of strings"),
        ({"strategy": "fixed", "separators": ("\n",)}, "takes no separators"),
    ],
)
def test_invalid_configurations_are_rejected(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ChunkingConfigError, match=message):
        ChunkingConfig(**kwargs)  # type: ignore[arg-type]


def test_config_id_is_128_bits_stable_and_sensitive_to_every_field() -> None:
    base = ChunkingConfig()
    identifier = config_id(base.to_dict())
    assert len(identifier) == CONFIG_ID_HEX_CHARS == 32
    assert identifier == config_id(dict(reversed(list(base.to_dict().items()))))
    variants = [
        ChunkingConfig(chunk_size=999),
        ChunkingConfig(separators=("\n\n", "\n")),
        ChunkingConfig(separators=("\n", "\n\n", ". ", " ")),
        ChunkingConfig("fixed"),
        ChunkingConfig("sliding", overlap=100),
        ChunkingConfig("sliding", overlap=101),
    ]
    identifiers = {config_id(config.to_dict()) for config in variants}
    assert len(identifiers) == len(variants) and identifier not in identifiers


# ---------------------------------------------------------------------------
# Bounded cost
# ---------------------------------------------------------------------------


@pytest.mark.timing
@pytest.mark.slow
@pytest.mark.parametrize(
    "unit",
    ["\n", "a", "\n\n a", ". ", "a" * 99 + " "],
    ids=["newlines", "no-separators", "alternating", "sentences", "words"],
)
def test_recursive_is_linear_on_pathological_text(unit: str) -> None:
    def work(repeat: int) -> Callable[[], None]:
        text = unit * repeat

        def split() -> None:
            count = sum(1 for _ in recursive_ranges(text, 1000, DEFAULT_SEPARATORS))
            assert count >= len(text) // 1000

        return split

    small_work = work(250_000 // len(unit) * 2)
    large_work = work(1_000_000 // len(unit) * 2)
    # Without coverage, `large` measures 0.004-0.40 s; under coverage up to
    # about 2.2 s. The absolute bound only catches gross (e.g. quadratic)
    # regressions; the ratio below is the linearity check.
    assert fastest_normal(large_work) < 10
    small, large = fastest(small_work, large_work)
    assert large / max(small, 1e-3) < 6  # 4x the input, at most 6x the time
