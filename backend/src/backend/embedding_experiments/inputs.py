"""Embedding inputs and token analysis (AFT-010).

Inputs are new strings derived from a contextual checkpoint; chunk records,
text, ids and hashes are never changed. Token counts come from the model's
own tokenizer, with special tokens and without truncation, so an input that
the model would silently cut is always visible.
"""

import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from backend.embedding_experiments.config import InputMode
from backend.ingestion.contextual import ContextualChunk

NORMALIZATION_VERSION = "1"
NORMALIZATION_RULE = (
    "contents-class chunks only: each run of 3 or more '.' (a dot leader) "
    "is replaced by one space; all other chunks are unchanged"
)
_DOT_LEADER = re.compile(r"\.{3,}")


def normalize_embedding_text(text: str, content_class: str) -> str:
    """Apply normalization version 1 to one contextual embedding text."""
    if content_class != "contents":
        return text
    return _DOT_LEADER.sub(" ", text)


def map_normalized_offset(text: str, content_class: str, offset: int) -> int:
    """Map an end offset in ``text`` to the same point after normalization.

    Uses the normalization's own pattern. Each dot leader (``m.start`` to
    ``m.end``) becomes one space, so later offsets shift left by
    ``len - 1``. An offset strictly inside a leader maps to the end of its
    replacement space: the whole replaced leader must be visible, which is
    the conservative choice.
    """
    if not 0 <= offset <= len(text):
        raise ValueError(f"offset {offset} outside text of length {len(text)}")
    if content_class != "contents":
        return offset
    shift = 0
    for m in _DOT_LEADER.finditer(text):
        if offset <= m.start():
            break
        if offset < m.end():
            return m.start() - shift + 1
        shift += m.end() - m.start() - 1
    return offset - shift


def prepare_inputs(chunks: Sequence[ContextualChunk], mode: InputMode) -> list[str]:
    """Return one embedding input per chunk, in chunk order."""
    if mode == "raw":
        return [c.text for c in chunks]
    if mode == "contextual":
        return [c.embedding_text for c in chunks]
    if mode == "normalized":
        return [
            normalize_embedding_text(c.embedding_text, c.content_class) for c in chunks
        ]
    raise ValueError(f"unknown input mode {mode!r}")


# A tokenizer is any callable with the Hugging Face signature used below.
Tokenizer = Callable[..., Any]


def count_tokens(tokenizer: Tokenizer, texts: Sequence[str]) -> list[int]:
    """Token count of each text, including special tokens, never truncated."""
    if not texts:
        return []
    encoded = tokenizer(list(texts), add_special_tokens=True, truncation=False)
    return [len(ids) for ids in encoded["input_ids"]]


def token_stats(
    counts: Sequence[int], content_classes: Sequence[str], limits: Sequence[int]
) -> dict[str, Any]:
    """Distribution of token counts, and what each sequence limit would cut."""
    if len(counts) != len(content_classes) or not counts:
        raise ValueError("token counts and content classes must align and be non-empty")
    array = np.asarray(counts)
    by_limit = {}
    for limit in sorted(set(limits)):
        over = array > limit
        by_class = Counter(c for c, o in zip(content_classes, over, strict=True) if o)
        by_limit[str(limit)] = {
            "oversized": int(over.sum()),
            "oversized_pct": round(float(over.mean() * 100), 2),
            "oversized_by_class": dict(sorted(by_class.items())),
            "discarded_if_truncated": int(np.clip(array - limit, 0, None).sum()),
        }
    return {
        "chunks": len(counts),
        "min": int(array.min()),
        "max": int(array.max()),
        "mean": round(float(array.mean()), 2),
        "median": float(np.median(array)),
        "p95": round(float(np.percentile(array, 95)), 2),
        "total": int(array.sum()),
        "limits": by_limit,
    }


def oversized(
    chunk_ids: Sequence[str], counts: Sequence[int], limit: int
) -> list[dict[str, Any]]:
    """The chunks over ``limit``: ids and counts only, never text."""
    return [
        {"chunk_id": cid, "tokens": n, "discarded": n - limit}
        for cid, n in zip(chunk_ids, counts, strict=True)
        if n > limit
    ]
