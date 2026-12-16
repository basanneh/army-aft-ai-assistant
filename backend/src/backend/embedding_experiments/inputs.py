"""Embedding inputs and token analysis (AFT-010).

Inputs are new strings derived from a contextual checkpoint; chunk records,
text, ids and hashes are never changed. Token counts come from the model's
own tokenizer, with special tokens and without truncation, so an input that
the model would silently cut is always visible.
"""

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from backend.embedding_experiments.config import InputMode
from backend.embeddings.inputs import (
    NORMALIZATION_RULE,
    NORMALIZATION_VERSION,
    Tokenizer,
    count_tokens,
    map_normalized_offset,
    normalize_embedding_text,
)
from backend.ingestion.contextual import ContextualChunk

# Normalization and token counting are shared with the production service
# (AFT-011): defined in backend.embeddings.inputs and re-exported here.
__all__ = [
    "NORMALIZATION_RULE",
    "NORMALIZATION_VERSION",
    "Tokenizer",
    "count_tokens",
    "map_normalized_offset",
    "normalize_embedding_text",
    "oversized",
    "prepare_inputs",
    "token_stats",
]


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
