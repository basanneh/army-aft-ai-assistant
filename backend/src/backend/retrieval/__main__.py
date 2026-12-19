"""Command-line semantic search (AFT-014).

Usage (from ``backend/``, with the database's PG* variables available)::

    HF_HUB_OFFLINE=1 uv run --group embeddings python -m backend.retrieval search \\
        "How do I perform the Turn and Lunge exercise?" \\
        --chunk-set-id 47 --space <64-hex fingerprint> \\
        [--top-k 5] [--chapter 5] [--content-class exercise] \\
        [--model bge-small] [--seq-len 512] [--repeat 20] [--show-text] [--json]

The collection is never chosen for you: pass the chunk set and the complete
embedding-space fingerprint. ``--model`` and ``--seq-len`` select the query
embedding service (loaded once, offline); a service whose space is not the
requested one is rejected. ``--repeat N`` (1-200) runs 2 warm-up searches,
then N timed ones, and reports median, p95, min and max per stage; results
are printed from the last run.

Chunk text is printed only with ``--show-text``: it is untrusted document
content. Logs never contain the query or chunk text.

Exit codes: 0 success (also for an empty result); 1 invalid request,
incompatible or missing collection, database or model error; 2 invalid
arguments.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

from backend.database import DatabaseConfigError, DatabaseConnectionError
from backend.embeddings import (
    DEFAULT_MODEL,
    MODELS,
    EmbeddingConfigError,
    EmbeddingInputError,
    EmbeddingService,
    EmbeddingValidationError,
    ModelLoadError,
)
from backend.ingestion.schema import CONTENT_CLASSES, bounded_text
from backend.retrieval.models import (
    DEFAULT_TOP_K,
    RetrievalError,
    RetrievalRequest,
    RetrievalResponse,
)
from backend.retrieval.semantic import SemanticRetriever

logger = logging.getLogger("backend.retrieval")

MAX_REPEAT = 200
WARMUP = 2
_STAGES = ("encoding_ms", "connection_ms", "database_ms", "total_ms")
_EXPECTED_ERRORS = (
    RetrievalError,  # includes InvalidRetrievalRequestError
    EmbeddingInputError,
    EmbeddingConfigError,
    EmbeddingValidationError,
    ModelLoadError,
    DatabaseConfigError,
    DatabaseConnectionError,
)


def _bounded_int(low: int, high: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"must be in {low}..{high}")
        return value

    return parse


def summarize(samples: Sequence[float]) -> dict[str, float]:
    """Median, p95 (linear interpolation), min and max in milliseconds."""
    array = np.asarray(samples, dtype=float)
    return {
        "median": round(float(np.median(array)), 2),
        "p95": round(float(np.percentile(array, 95)), 2),
        "min": round(float(array.min()), 2),
        "max": round(float(array.max()), 2),
    }


def _result_dict(response: RetrievalResponse, show_text: bool) -> dict[str, Any]:
    data = dataclasses.asdict(response)
    if not show_text:
        for result in data["results"]:
            result.pop("text")
    return data


def _print_text(response: RetrievalResponse, show_text: bool) -> None:
    c = response.collection
    print(
        f"collection: chunk set {c.chunk_set_id}, {c.edition_id} "
        f"({c.publication_number}), verification {c.verification}, "
        f"PDF fingerprint verified {c.pdf_fingerprint_verified}, "
        f"model {c.model_id}, space {c.space_fingerprint}"
    )
    if not response.results:
        print("no matching eligible chunks")
    for r in response.results:
        labels = ", ".join(f"{p.page_number}={p.label}" for p in r.page_labels)
        chapter = "-" if r.chapter is None else f"{r.chapter.number} {r.chapter.title}"
        print(
            f"\n#{r.rank}  similarity {r.similarity:.4f}  distance {r.distance:.4f}"
            f"\n    chunk    {r.chunk_id}"
            f"\n    chapter  {chapter} | class {r.content_class}"
            f"\n    heading  {' > '.join(r.contextual_heading_path)}"
            f"\n    pages    {list(r.pages)} (printed: {labels})"
        )
        if show_text:
            print("    text     " + r.text.replace("\n", "\n             "))


def _search(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.retrieval search",
        description="Exact cosine-distance search in one stored collection.",
    )
    parser.add_argument("query", help="Natural-language question (bare, no prefix).")
    parser.add_argument("--chunk-set-id", type=int, required=True)
    parser.add_argument(
        "--space", required=True, help="Complete 64-hex embedding-space fingerprint."
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--chapter", type=int, default=None)
    parser.add_argument("--content-class", choices=CONTENT_CLASSES, default=None)
    parser.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL)
    parser.add_argument(
        "--seq-len", type=int, default=None, help="Default: the model's own limit."
    )
    parser.add_argument(
        "--repeat",
        type=_bounded_int(1, MAX_REPEAT),
        default=None,
        help=f"Time N searches (1-{MAX_REPEAT}) after {WARMUP} warm-ups.",
    )
    parser.add_argument("--show-text", action="store_true", help="Print chunk text.")
    parser.add_argument("--json", action="store_true", help="Print JSON.")
    args = parser.parse_args(argv)

    try:
        request = RetrievalRequest(
            query=args.query,
            chunk_set_id=args.chunk_set_id,
            space_fingerprint=args.space,
            top_k=args.top_k,
            chapter=args.chapter,
            content_class=args.content_class,
        )
        service = EmbeddingService.load(args.model, seq_len=args.seq_len, offline=True)
        retriever = SemanticRetriever(service)
        response = retriever.search(request)
        latency = None
        if args.repeat:
            for _ in range(WARMUP - 1):  # the first search above was a warm-up
                retriever.search(request)
            runs = [retriever.search(request) for _ in range(args.repeat)]
            response = runs[-1]
            latency = {
                stage: summarize([getattr(r.timings, stage) for r in runs])
                for stage in _STAGES
            }
    except _EXPECTED_ERRORS as error:
        logger.error("%s: %s", type(error).__name__, bounded_text(str(error), 1000))
        return 1

    if args.json:
        data = _result_dict(response, args.show_text)
        if latency is not None:
            data["latency"] = {"runs": args.repeat, "warmup": WARMUP, **latency}
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0
    _print_text(response, args.show_text)
    t = response.timings
    print(
        f"\ntimings (ms): encoding {t.encoding_ms:.2f}, connection "
        f"{t.connection_ms:.2f}, database {t.database_ms:.2f}, total {t.total_ms:.2f}"
    )
    if latency is not None:
        print(f"\nlatency over {args.repeat} runs after {WARMUP} warm-ups (ms):")
        for stage, s in latency.items():
            print(
                f"  {stage:14} median {s['median']:8.2f}  p95 {s['p95']:8.2f}"
                f"  min {s['min']:8.2f}  max {s['max']:8.2f}"
            )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if not argv or argv[0] != "search":
        print("usage: python -m backend.retrieval search QUERY ...", file=sys.stderr)
        return 2
    return _search(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
