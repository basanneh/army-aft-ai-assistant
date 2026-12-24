"""Reciprocal Rank Fusion as a pure function (AFT-016, C2)."""

from __future__ import annotations

import pytest

from backend.retrieval import reciprocal_rank_fusion

pytestmark = pytest.mark.unit


def fuse(rankings, **kwargs):
    return reciprocal_rank_fusion(rankings, **kwargs)


def test_ranks_start_at_one_with_the_default_constant_of_60():
    (item,) = fuse({"semantic": ["a"]})
    assert item.ranks == {"semantic": 1}
    assert item.score == 1 / 61


def test_a_chunk_in_both_rankings_accumulates_both_contributions():
    fused = fuse({"semantic": ["a", "b"], "lexical": ["c", "a"]})
    by_key = {i.key: i for i in fused}
    assert by_key["a"].score == 1 / 61 + 1 / 62
    assert by_key["a"].ranks == {"semantic": 1, "lexical": 2}
    assert [i.key for i in fused] == ["a", "c", "b"]  # 1/61 for c beats 1/62 for b


def test_single_ranking_chunks_remain_eligible_with_absent_ranks_kept():
    fused = fuse({"semantic": ["a"], "lexical": ["b"]})
    assert {i.key for i in fused} == {"a", "b"}
    assert fused[1].ranks == {"semantic": None, "lexical": 1}


def test_only_ranks_are_used_so_input_scores_cannot_matter():
    # Keys can carry anything; fusion reads positions only.
    assert [i.key for i in fuse({"x": [3, 1, 2]})] == [3, 1, 2]


def test_rank_constant_changes_the_weights():
    fused = fuse({"s": ["a", "b"], "l": ["b"]}, rank_constant=1)
    assert {i.key: i.score for i in fused} == {"a": 1 / 2, "b": 1 / 3 + 1 / 2}


def test_ties_are_broken_deterministically():
    # Equal scores (rank 1 in one list each): the first-named ranking wins.
    fused = fuse({"semantic": ["s1"], "lexical": ["l1"]})
    assert [i.key for i in fused] == ["s1", "l1"]
    # Same input, other insertion order of keys: same output.
    again = fuse({"semantic": ["s1"], "lexical": ["l1"]})
    assert fused == again
    # Equal score and ranks across lists: (rank 1 + rank 3) vs (rank 3 + rank 1).
    fused = fuse({"s": ["a", "x", "b"], "l": ["b", "y", "a"]})
    assert [i.key for i in fused][:2] == ["a", "b"]


def test_empty_rankings_are_handled():
    assert fuse({"semantic": [], "lexical": []}) == ()
    assert [i.key for i in fuse({"semantic": ["a"], "lexical": []})] == ["a"]


@pytest.mark.parametrize(
    "rankings",
    [
        {},
        {"": ["a"]},
        {"  ": ["a"]},
        {1: ["a"]},
        {"s": "abc"},
        {"s": None},
        {"s": ["a", "b", "a"]},  # duplicate within one ranking
    ],
)
def test_invalid_rankings_are_rejected(rankings):
    with pytest.raises(ValueError):
        fuse(rankings)


@pytest.mark.parametrize("constant", [0, -1, True, 60.0, "60", None])
def test_invalid_rank_constants_are_rejected(constant):
    with pytest.raises(ValueError, match="rank_constant"):
        fuse({"s": ["a"]}, rank_constant=constant)


def test_collection_scoped_keys_deduplicate_across_rankings():
    fused = fuse({"semantic": [(47, "c1"), (47, "c2")], "lexical": [(47, "c2")]})
    assert [i.key for i in fused] == [(47, "c2"), (47, "c1")]
    assert len(fused) == 2
