"""BM25 over PostgreSQL's stored lexemes, in memory (AFT-016 follow-up).

Not the same as :mod:`backend.retrieval.lexical`, which ranks with
PostgreSQL ``ts_rank_cd`` and requires **every** query word to match. BM25
adds up a score for each query word that a chunk contains::

    score(q, d) = sum over distinct lexemes t of q:
        idf(t) * tf / (tf + k1 * (1 - b + b * len(d) / avg_len))

    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))

``tf`` is how often ``t`` occurs in ``d``, ``df`` how many chunks contain it,
``N`` the number of chunks, and ``len`` a chunk's number of lexeme
occurrences (stop words are not counted). This is Lucene's variant: the ``1 +``
keeps the IDF positive for words in most chunks, and the constant factor
``k1 + 1`` of the original formula is left out, which changes no order.
``k1 = 1.2`` and ``b = 0.75`` are the usual values, not tuned here. Scores
order the chunks of one query; they are not probabilities.

**Words** come from ``aft.chunks.search_vector``: the number of positions of a
lexeme is its term frequency. PostgreSQL parses the question with the same
English configuration, so both sides follow the same rules. A word repeated in
the question counts once. PostgreSQL keeps at most 255 positions per lexeme and
none beyond 16,383; a chunk that reaches either limit is refused, because its
counts could be wrong.

**Statistics are collection-wide:** ``N``, ``df`` and ``avg_len`` cover every
eligible chunk of the chunk set. Chapter and content-class filters only limit
which chunks can be returned, before the top K is taken. A chunk's score is
therefore the same with and without a filter.

**Lifecycle:** :meth:`Bm25Retriever.build` reads one chunk set in one snapshot.
The index never changes afterwards, so threads share it without a lock. Each
search compares a digest of everything the index was built from, in the same
snapshot as the search. A difference raises :class:`LexicalIndexError`; it is
never rebuilt or bypassed silently. To refresh it, build a new one (the API:
restart).
"""

from __future__ import annotations

import heapq
import logging
import math
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import psycopg

from backend.database import connect as default_connect
from backend.retrieval.lexical import LexicalRetriever
from backend.retrieval.models import (
    BM25,
    CollectionNotFoundError,
    LexicalIndexError,
    LexicalRequest,
    RetrievalDatabaseError,
)
from backend.retrieval.semantic import _check_schema, _ms, read_only_transaction
from backend.vector_store.ingest import _sanitized

logger = logging.getLogger(__name__)

K1 = 1.2
B = 0.75

MAX_POSITIONS = 255
MAX_POSITION = 16_383
"""PostgreSQL's limits for one lexeme in one ``tsvector``."""

_IDENTITY = """
SELECT cs.checkpoint_sha256::text AS checkpoint_sha256, i.chunks, i.digest
FROM aft.chunk_sets cs
CROSS JOIN LATERAL (
    SELECT count(*) AS chunks,
           encode(sha256(convert_to(coalesce(string_agg(
               encode(sha256(convert_to(jsonb_build_array(
                   c.ordinal, c.chunk_id, c.chapter_number, c.content_class,
                   c.search_vector::text)::text, 'UTF8')), 'hex'),
               '' ORDER BY c.ordinal), ''), 'UTF8')), 'hex') AS digest
    FROM aft.chunks c
    WHERE c.chunk_set_id = cs.chunk_set_id AND c.eligible
) i
WHERE cs.chunk_set_id = %(chunk_set_id)s
"""
"""Everything the index is built from, reduced to one digest. A changed text
changes ``search_vector``, which PostgreSQL generates from it."""

DOCUMENTS_SQL = """
SELECT c.ordinal, c.chunk_id, c.chapter_number, c.content_class,
       ARRAY(SELECT u.lexeme FROM unnest(c.search_vector) u
             ORDER BY u.lexeme COLLATE "C") AS lexemes,
       ARRAY(SELECT coalesce(cardinality(u.positions), 0)
             FROM unnest(c.search_vector) u
             ORDER BY u.lexeme COLLATE "C") AS frequencies,
       (SELECT max(p) FROM unnest(c.search_vector) u, unnest(u.positions) p)
           AS last_position
FROM aft.chunks c
WHERE c.chunk_set_id = %(chunk_set_id)s AND c.eligible
ORDER BY c.ordinal
"""

QUERY_SQL = """
SELECT tsvector_to_array(to_tsvector('english'::regconfig, %(query)s)) AS lexemes
"""

ROWS_SQL = """
SELECT c.chunk_id, c.ordinal, c.section_id, c.text, c.text_sha256,
       c.pages, c.page_labels::text AS page_labels_json,
       c.source_spans::text AS source_spans_json,
       c.chapter_number, c.chapter_title,
       c.heading_path, c.contextual_heading_path,
       c.content_class, c.region, c.drill_group_id, c.heading_only, c.damaged
FROM aft.chunks c
WHERE c.chunk_set_id = %(chunk_set_id)s AND c.eligible
  AND c.chunk_id = ANY(%(chunk_ids)s)
"""


@dataclass(frozen=True, slots=True)
class Bm25Document:
    """One chunk as the index sees it. ``terms`` maps a lexeme to its count."""

    ordinal: int
    chunk_id: str
    terms: Mapping[str, int]
    chapter: int | None = None
    content_class: str | None = None


@dataclass(frozen=True, slots=True)
class IndexIdentity:
    """Which stored rows an index was built from."""

    chunk_set_id: int
    checkpoint_sha256: str
    chunks: int
    digest: str


class Bm25Index:
    """An immutable BM25 index. Pure: no I/O.

    Each posting holds the finished contribution of one lexeme to one chunk,
    so a search only adds numbers.
    """

    __slots__ = ("_documents", "_postings", "average_length", "postings")

    def __init__(
        self, documents: Iterable[Bm25Document], *, k1: float = K1, b: float = B
    ) -> None:
        if not (math.isfinite(k1) and k1 >= 0 and 0 <= b <= 1):
            raise ValueError("k1 must be at least 0 and b within 0..1")
        docs = sorted(documents, key=lambda d: d.ordinal)
        if not docs:
            raise ValueError("at least one document is required")
        if len({d.ordinal for d in docs}) != len(docs) or len(
            {d.chunk_id for d in docs}
        ) != len(docs):
            raise ValueError("ordinals and chunk ids must be unique")
        if any(n < 1 for d in docs for n in d.terms.values()):
            raise ValueError("term frequencies must be positive")

        lengths = [sum(d.terms.values()) for d in docs]
        self.average_length = sum(lengths) / len(docs)
        found: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for position, document in enumerate(docs):
            for term, frequency in document.terms.items():
                found[term].append((position, frequency))

        def weight(idf: float, position: int, tf: int) -> float:
            relative = lengths[position] / self.average_length
            return idf * tf / (tf + k1 * (1 - b + b * relative))

        self._postings: dict[str, tuple[tuple[int, float], ...]] = {}
        for term, entries in found.items():
            idf = inverse_document_frequency(len(docs), len(entries))
            self._postings[term] = tuple((p, weight(idf, p, tf)) for p, tf in entries)
        self.postings = sum(len(entries) for entries in found.values())
        # Without the terms: they are only needed for building.
        self._documents = tuple((d.chunk_id, d.chapter, d.content_class) for d in docs)

    def __len__(self) -> int:
        return len(self._documents)

    @property
    def terms(self) -> int:
        return len(self._postings)

    def search(
        self,
        lexemes: Iterable[str],
        top_k: int,
        *,
        chapter: int | None = None,
        content_class: str | None = None,
    ) -> list[tuple[str, float]]:
        """At most ``top_k`` ``(chunk_id, score)``, best first.

        Only chunks that contain a query lexeme are returned, so the result can
        be shorter or empty. Ties keep document order. Lexemes are added in
        sorted order: the float result does not depend on the query's order.
        """
        scores: dict[int, float] = defaultdict(float)
        for lexeme in sorted(set(lexemes)):
            for position, contribution in self._postings.get(lexeme, ()):
                scores[position] += contribution
        allowed = (
            (-score, position)
            for position, score in scores.items()
            if (chapter is None or self._documents[position][1] == chapter)
            and (content_class is None or self._documents[position][2] == content_class)
        )
        best = heapq.nsmallest(top_k, allowed)
        return [(self._documents[position][0], -score) for score, position in best]


def inverse_document_frequency(documents: int, containing: int) -> float:
    """Lucene's IDF: always positive, larger for rarer words."""
    return math.log(1 + (documents - containing + 0.5) / (containing + 0.5))


def _read_identity(cur: psycopg.Cursor, chunk_set_id: int) -> IndexIdentity:
    cur.execute(_IDENTITY, {"chunk_set_id": chunk_set_id}, prepare=False)
    row = cur.fetchone()
    if row is None:
        raise CollectionNotFoundError(f"chunk set {chunk_set_id} does not exist")
    return IndexIdentity(
        chunk_set_id, row["checkpoint_sha256"], row["chunks"], row["digest"]
    )


def _document(row: Mapping[str, Any]) -> Bm25Document:
    frequencies: Sequence[int] = row["frequencies"]
    # 0: a vector without positions, which has no term frequencies.
    if any(not 0 < n < MAX_POSITIONS for n in frequencies) or (
        row["last_position"] is not None and row["last_position"] >= MAX_POSITION
    ):
        raise LexicalIndexError(
            f"chunk at position {row['ordinal']} has incomplete term frequencies"
        )
    return Bm25Document(
        ordinal=row["ordinal"],
        chunk_id=row["chunk_id"],
        terms=dict(zip(row["lexemes"], frequencies, strict=True)),
        chapter=row["chapter_number"],
        content_class=row["content_class"],
    )


class Bm25Retriever(LexicalRetriever):
    """BM25 retrieval over one chunk set, with :class:`LexicalRetriever`'s
    request, response, transaction and error rules.

    Safe to share between threads: nothing changes after construction, and
    each search uses its own connection.
    """

    method = BM25

    def __init__(
        self,
        index: Bm25Index,
        identity: IndexIdentity,
        *,
        connect: Callable[[], psycopg.Connection] = default_connect,
    ) -> None:
        super().__init__(connect=connect)
        self.index = index
        self.identity = identity

    @classmethod
    def build(
        cls,
        chunk_set_id: int,
        *,
        connect: Callable[[], psycopg.Connection] = default_connect,
    ) -> Bm25Retriever:
        """Read one chunk set and index its eligible chunks.

        Raises:
            CollectionNotFoundError: No such chunk set, or no eligible chunks.
            LexicalIndexError: Stored term frequencies are incomplete.
            RetrievalDatabaseError: A sanitized database error.
            RetrievalError: An outdated schema.
            DatabaseConfigError, DatabaseConnectionError: From ``connect``.
        """
        started = time.perf_counter()
        with (
            _sanitized(RetrievalDatabaseError),
            connect() as conn,
            read_only_transaction(conn) as cur,
        ):
            _check_schema(cur)
            identity = _read_identity(cur, chunk_set_id)
            cur.execute(DOCUMENTS_SQL, {"chunk_set_id": chunk_set_id}, prepare=False)
            documents = [_document(row) for row in cur.fetchall()]
        if not documents:
            raise CollectionNotFoundError(
                f"chunk set {chunk_set_id} has no eligible chunks"
            )
        index = Bm25Index(documents)
        logger.info(
            "BM25 index: %d chunks, %d terms, %d postings from chunk set %d in %.1f ms",
            len(index),
            index.terms,
            index.postings,
            chunk_set_id,
            _ms(time.perf_counter() - started),
        )
        return cls(index, identity, connect=connect)

    def rows(
        self, cur: psycopg.Cursor, request: LexicalRequest
    ) -> list[dict[str, Any]]:
        """Search the index, then read the chunks, all in ``cur``'s snapshot.

        Raises:
            LexicalIndexError: The index is for another chunk set, or the
                stored collection is not the one it was built from.
        """
        if request.chunk_set_id != self.identity.chunk_set_id:
            raise LexicalIndexError(
                f"the BM25 index is for chunk set {self.identity.chunk_set_id}, "
                f"not {request.chunk_set_id}"
            )
        if _read_identity(cur, request.chunk_set_id) != self.identity:
            raise LexicalIndexError(
                f"chunk set {request.chunk_set_id} changed after its BM25 index "
                "was built; build the index again (restart the server)"
            )
        cur.execute(QUERY_SQL, {"query": request.query}, prepare=False)
        hits = self.index.search(
            cur.fetchone()["lexemes"],
            request.top_k,
            chapter=request.chapter,
            content_class=request.content_class,
        )
        if not hits:
            return []
        cur.execute(
            ROWS_SQL,
            {
                "chunk_set_id": request.chunk_set_id,
                "chunk_ids": [chunk_id for chunk_id, _ in hits],
            },
            prepare=False,
        )
        stored = {row["chunk_id"]: row for row in cur.fetchall()}
        return [stored[chunk_id] | {"lexical_score": score} for chunk_id, score in hits]
