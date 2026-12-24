"""Reciprocal Rank Fusion (AFT-016): a pure function, no I/O.

For each key, ``score = sum(1 / (rank_constant + rank))`` over the rankings
that contain it, where ``rank`` is its 1-based position. Only positions are
used: cosine similarities and lexical scores live on different scales and
are never combined. A key found by several rankings accumulates every
contribution; a key found by one ranking keeps its single contribution.

Example with ``rank_constant = 60``: a chunk ranked 1st semantically and 3rd
lexically scores ``1/61 + 1/63 ≈ 0.0323``; a chunk ranked 1st by one method
only scores ``1/61 ≈ 0.0164``. The score orders results; it is not a
probability, a confidence or a relevance estimate.

Order is total and deterministic: score descending, then the best (smallest)
rank, then the ranks in the order the rankings were given (absent last), then
the key itself. Contributions are summed in ranking order, so the float
result does not depend on hashing or input iteration order.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

DEFAULT_RANK_CONSTANT = 60


@dataclass(frozen=True, slots=True)
class FusedItem[K: Hashable]:
    key: K
    score: float
    ranks: Mapping[str, int | None]
    """Ranking name -> 1-based rank in that ranking, ``None`` if absent."""


def reciprocal_rank_fusion[K: Hashable](
    rankings: Mapping[str, Sequence[K]],
    *,
    rank_constant: int = DEFAULT_RANK_CONSTANT,
) -> tuple[FusedItem[K], ...]:
    """Fuse ranked key lists by RRF; every key that appears is kept.

    ``rankings`` maps a name (e.g. ``"semantic"``) to keys in rank order,
    best first; position 0 is rank 1. Keys must be comparable with each other
    (used only as the final tie-break). Empty rankings are valid; all empty
    gives an empty result.

    Raises:
        ValueError: No rankings, a blank or non-string name, a rank constant
            that is not a positive integer (``bool`` included), or a key
            repeated within one ranking.
    """
    if type(rank_constant) is not int or rank_constant < 1:
        raise ValueError(
            f"rank_constant must be a positive integer, not {rank_constant!r}"
        )
    if not isinstance(rankings, Mapping) or not rankings:
        raise ValueError("at least one ranking is required")
    names = list(rankings)
    ranks: dict[K, dict[str, int]] = {}
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("ranking names must be non-blank strings")
        keys = rankings[name]
        if isinstance(keys, (str, bytes)) or not isinstance(keys, Sequence):
            raise ValueError(f"ranking {name!r} must be a sequence of keys")
        seen: set[K] = set()
        for position, key in enumerate(keys, start=1):
            if key in seen:
                raise ValueError(
                    f"ranking {name!r} contains a duplicate key at rank {position}"
                )
            seen.add(key)
            ranks.setdefault(key, {})[name] = position

    items = []
    for key, found in ranks.items():
        score = 0.0
        for name in names:  # fixed summation order
            if name in found:
                score += 1.0 / (rank_constant + found[name])
        items.append(
            FusedItem(key=key, score=score, ranks={n: found.get(n) for n in names})
        )
    absent = float("inf")

    def order(item: FusedItem[K]) -> tuple:
        per = tuple(absent if r is None else r for r in item.ranks.values())
        return (-item.score, min(per), per, item.key)

    return tuple(sorted(items, key=order))
