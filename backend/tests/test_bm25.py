"""BM25 scoring, index identity and API wiring, without a database."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from backend.api.errors import ERROR_MAP
from backend.retrieval import (
    BM25,
    TS_RANK_CD,
    Bm25Retriever,
    LexicalIndexError,
    LexicalRequest,
    LexicalRetriever,
    RetrievalError,
)
from backend.retrieval import bm25 as bm25_module
from backend.retrieval.bm25 import (
    Bm25Document,
    Bm25Index,
    IndexIdentity,
    _document,
    inverse_document_frequency,
)

pytestmark = pytest.mark.unit


def index(*texts: str, **options: Any) -> Bm25Index:
    """Chunk ``c0`` holds the words of the first text, and so on."""
    return Bm25Index(
        [
            Bm25Document(i, f"c{i}", {w: text.split().count(w) for w in text.split()})
            for i, text in enumerate(texts)
        ],
        **options,
    )


def ids(hits: list[tuple[str, float]]) -> list[str]:
    return [chunk_id for chunk_id, _ in hits]


# --------------------------------------------------------------------- scoring


def test_scores_match_a_calculation_by_hand() -> None:
    # N = 3, lengths 3, 1, 2, so the average length is 2.
    found = dict(index("run run jump", "run", "lift lift").search(["run", "jump"], 3))
    idf_run = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))  # in 2 of 3 chunks
    idf_jump = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))  # in 1 of 3 chunks
    # k1 * (1 - b + b * len / avg): 1.65 for length 3 and 0.75 for length 1.
    assert found == {
        "c0": pytest.approx(idf_run * 2 / (2 + 1.65) + idf_jump * 1 / (1 + 1.65)),
        "c1": pytest.approx(idf_run * 1 / (1 + 0.75)),
    }


def test_a_rare_term_outweighs_a_common_one() -> None:
    hits = index("drill a", "drill b", "drill c", "rower d").search(
        ["drill", "rower"], 4
    )
    assert ids(hits) == ["c3", "c0", "c1", "c2"]
    # Lucene's variant stays positive even for a term in every chunk.
    assert 0 < inverse_document_frequency(4, 4) < inverse_document_frequency(4, 1)


def test_repeated_terms_add_less_each_time() -> None:
    # Equal lengths, so only the frequency of "run" differs.
    scores = dict(index("run x y z", "run run y z", "run run run z").search(["run"], 3))
    first, second, third = scores["c0"], scores["c1"], scores["c2"]
    assert first < second < third
    assert third - second < second - first


def test_longer_chunks_are_penalized_unless_b_is_zero() -> None:
    texts = ("run a b c d e f g", "run a")
    assert ids(index(*texts).search(["run"], 2)) == ["c1", "c0"]
    (_, long), (_, short) = index(*texts, b=0.0).search(["run"], 2)
    assert long == short


def test_ties_keep_document_order_whatever_the_input_order() -> None:
    documents = [Bm25Document(i, f"c{9 - i}", {"run": 1}) for i in range(10)]
    expected = [f"c{9 - i}" for i in range(4)]
    for order in (documents, documents[::-1]):
        assert ids(Bm25Index(order).search(["run"], 4)) == expected


def test_the_result_does_not_depend_on_the_query_order_or_repetition() -> None:
    built = index("a b c", "c b", "a a c", "d")
    expected = built.search(["a", "b", "c"], 4)
    assert built.search(["c", "a", "b"], 4) == expected
    assert built.search(["b", "c", "a", "a"], 4) == expected


@pytest.mark.parametrize("lexemes", [[], ["unknown"]])
def test_no_lexeme_or_no_match_is_an_empty_result(lexemes: list[str]) -> None:
    assert index("run", "jump").search(lexemes, 5) == []


def test_filters_choose_chunks_but_do_not_change_scores() -> None:
    built = Bm25Index(
        [
            Bm25Document(0, "a", {"run": 3}, chapter=1, content_class="exercise"),
            Bm25Document(1, "b", {"run": 2}, chapter=2, content_class="exercise"),
            Bm25Document(2, "c", {"run": 1}, chapter=2, content_class="narrative"),
        ]
    )
    scores = dict(built.search(["run"], 3))
    # Applied before the top K: "a" would have used the only place.
    assert built.search(["run"], 1, chapter=2) == [("b", scores["b"])]
    assert built.search(["run"], 3, content_class="narrative") == [("c", scores["c"])]
    assert built.search(["run"], 3, chapter=9) == []


@pytest.mark.parametrize(
    ("documents", "options"),
    [
        ([], {}),
        ([Bm25Document(0, "a", {}), Bm25Document(0, "b", {})], {}),
        ([Bm25Document(0, "a", {}), Bm25Document(1, "a", {})], {}),
        ([Bm25Document(0, "a", {"run": 0})], {}),
        ([Bm25Document(0, "a", {"run": 1})], {"k1": -1}),
        ([Bm25Document(0, "a", {"run": 1})], {"b": 1.1}),
        ([Bm25Document(0, "a", {"run": 1})], {"k1": math.nan}),
    ],
)
def test_invalid_input_is_rejected(documents: Any, options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Bm25Index(documents, **options)


def test_chunks_without_any_lexeme_do_not_break_the_index() -> None:
    built = Bm25Index([Bm25Document(0, "a", {}), Bm25Document(1, "b", {})])
    assert (len(built), built.terms, built.search(["run"], 1)) == (2, 0, [])


def test_agrees_with_bm25s_on_identical_tokens() -> None:
    """Optional: ``bm25s`` is not a dependency of this project."""
    bm25s = pytest.importorskip("bm25s")
    words = ["run", "jump", "lift", "carry", "drill", "row", "press"]
    # Lengths and frequencies vary; no randomness.
    docs = [
        [words[(i * j + i) % len(words)] for j in range(1 + i % 11)] for i in range(60)
    ]
    reference = bm25s.BM25(method="lucene", k1=1.2, b=0.75)
    reference.index(docs, show_progress=False)
    ours = index(*(" ".join(d) for d in docs))
    for query in (["run"], ["jump", "press"], words):
        known = [w for w in query if any(w in d for d in docs)]
        mine = dict(ours.search(query, 60))
        for i, score in enumerate(reference.get_scores(known)):
            assert mine.get(f"c{i}", 0.0) == pytest.approx(float(score), abs=1e-5)


def test_threads_share_one_index() -> None:
    built = index(*(f"run {'x ' * i}jump" for i in range(50)))
    expected = built.search(["run", "x"], 20)
    with ThreadPoolExecutor(8) as pool:
        results = pool.map(lambda _: built.search(["x", "run"], 20), range(200))
        assert all(result == expected for result in results)


# ------------------------------------------------------------- stored frequencies


def stored(**changes: Any) -> dict[str, Any]:
    return {
        "ordinal": 3,
        "chunk_id": "c",
        "chapter_number": 5,
        "content_class": "exercise",
        "lexemes": ["jump", "run"],
        "frequencies": [1, 2],
        "last_position": 9,
        **changes,
    }


def test_stored_positions_become_term_frequencies() -> None:
    assert _document(stored()) == Bm25Document(
        3, "c", {"jump": 1, "run": 2}, 5, "exercise"
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"frequencies": [1, 0]},  # a vector without positions
        {"frequencies": [1, 255]},  # PostgreSQL keeps no more than this
        {"last_position": 16_383},
    ],
)
def test_incomplete_term_frequencies_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(LexicalIndexError, match="incomplete term frequencies"):
        _document(stored(**changes))


# ---------------------------------------------------------------------- identity

IDENTITY = IndexIdentity(47, "a" * 64, 2, "b" * 64)


class Cursor:
    """Answers the identity query, then the query's lexemes."""

    def __init__(self, **identity: Any) -> None:
        self.identity: dict[str, Any] = {
            "checkpoint_sha256": "a" * 64,
            "chunks": 2,
            "digest": "b" * 64,
            **identity,
        }
        self.statements: list[str] = []

    def execute(self, sql: str, params: Any, *, prepare: bool) -> None:
        assert prepare is False
        self.statements.append(sql)

    def fetchone(self) -> dict[str, Any]:
        last = self.statements[-1]
        return self.identity if last == bm25_module._IDENTITY else {"lexemes": []}


def retriever() -> Bm25Retriever:
    def never() -> Any:
        raise AssertionError("no connection expected")

    return Bm25Retriever(index("run", "jump"), IDENTITY, connect=never)


def request(chunk_set_id: int = 47) -> LexicalRequest:
    return LexicalRequest(query="the of", chunk_set_id=chunk_set_id)


def test_a_query_without_lexemes_matches_nothing() -> None:
    cursor = Cursor()
    assert retriever().rows(cursor, request()) == []  # type: ignore[arg-type]
    assert cursor.statements == [bm25_module._IDENTITY, bm25_module.QUERY_SQL]


@pytest.mark.parametrize(
    "changes",
    [{"checkpoint_sha256": "c" * 64}, {"chunks": 3}, {"digest": "c" * 64}],
)
def test_a_changed_collection_is_refused_before_searching(
    changes: dict[str, Any],
) -> None:
    cursor = Cursor(**changes)
    with pytest.raises(LexicalIndexError, match="changed after its BM25 index"):
        retriever().rows(cursor, request())  # type: ignore[arg-type]
    assert cursor.statements == [bm25_module._IDENTITY]


def test_an_index_for_another_chunk_set_is_refused() -> None:
    cursor = Cursor()
    with pytest.raises(LexicalIndexError, match="for chunk set 47, not 48"):
        retriever().rows(cursor, request(48))  # type: ignore[arg-type]
    assert cursor.statements == []


def test_index_errors_are_server_errors_not_missing_evidence() -> None:
    entry = next(c for c in LexicalIndexError.__mro__ if c in ERROR_MAP)
    assert entry is RetrievalError
    assert (ERROR_MAP[entry].status, ERROR_MAP[entry].code) == (
        500,
        "server_misconfigured",
    )


def test_the_two_lexical_methods_are_named_differently() -> None:
    assert (LexicalRetriever.method, Bm25Retriever.method) == (TS_RANK_CD, BM25)
    assert TS_RANK_CD != BM25
