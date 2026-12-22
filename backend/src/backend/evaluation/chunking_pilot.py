"""Chunking pilot: recursive vs semantic (and fixed, sliding) — AFT-015 step 5.

Offline and isolated: every collection is embedded in memory with the pinned
BGE Small service and searched with exact cosine similarity (NumPy, ties in
chunk order as in production). Nothing is written to PostgreSQL; the existing
checkpoints are only read. Development split only.

Before comparing, the offline recursive collection is checked against the
PostgreSQL baseline: its top-5 rankings must equal the step 3 report's.

Usage (from ``backend/``)::

    HF_HUB_OFFLINE=1 uv run --group embeddings python -m backend.evaluation.chunking_pilot \\
        --baseline ../reports/evaluation/<step-3 report>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import tracemalloc
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from backend.embeddings import EmbeddingService
from backend.embeddings.inputs import document_input
from backend.evaluation.experiments import context_size, summarize_run
from backend.evaluation.harness import Ranking, evaluate
from backend.evaluation.mapping import (
    CollectionChunk,
    CollectionInfo,
    check_identity,
    map_evidence,
)
from backend.evaluation.metrics import EvaluationInputError, Interval, RankedChunk
from backend.evaluation.semantic_chunking import (
    SemanticChunkingConfig,
    semantic_document,
)
from backend.evaluation.splits import load_development
from backend.ingestion.cleaning import read_bounded_bytes
from backend.ingestion.contextual import ContextualChunk, load_contextual_json
from backend.ingestion.segmentation import load_segmented_json

REPO = Path(__file__).resolve().parents[4]
PROCESSED = REPO / "data" / "processed"
KS = (5, 10)
DEPTH = 20
PILOT_CONFIGS = (
    SemanticChunkingConfig(max_chars=1000, boundary_percentile=80.0),
    SemanticChunkingConfig(max_chars=1500, boundary_percentile=80.0),
)
EXISTING = ("recursive-1000", "fixed-1000", "sliding-1000-150")


def _spread(values: Sequence[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    return {
        "min": round(float(a.min()), 1),
        "median": round(float(np.median(a)), 1),
        "p95": round(float(np.percentile(a, 95)), 1),
        "max": round(float(a.max()), 1),
    }


class OfflineCollection:
    """Eligible chunks, their vectors and an exact cosine ranker."""

    def __init__(
        self, name: str, chunks: Sequence[ContextualChunk], service: EmbeddingService
    ):
        self.name = name
        self.all_chunks = tuple(chunks)
        prepared = [document_input(c) for c in chunks]
        self.chunks = tuple(
            c for c, p in zip(chunks, prepared, strict=True) if p.strip()
        )
        self.eligible_ids = {c.chunk_id for c in self.chunks}
        self.input_tokens = [
            service.count_tokens(p) for p in prepared if p.strip()
        ]  # fmt: skip
        self.over_budget = sum(t > service.seq_len for t in self.input_tokens)
        if self.over_budget:
            # Never truncate: such a collection is reported, not embedded.
            self.vectors = np.zeros((0, 384), dtype=np.float32)
            self.embed_seconds = self.embed_peak_mb = 0.0
            self.ranked = []
            return
        tracemalloc.start()
        started = time.perf_counter()
        self.vectors = service.embed_chunks(self.chunks).astype(np.float32)
        self.embed_seconds = time.perf_counter() - started
        self.embed_peak_mb = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
        self.ranked = [
            RankedChunk(0, c.chunk_id, c.document_id, c.edition_id,
                        tuple(Interval(s.page_number, s.start, s.end) for s in c.source_spans))
            for c in self.chunks
        ]  # fmt: skip

    def ranker(self, query_vectors: Mapping[str, np.ndarray]):
        def rank(query: str, top_k: int) -> Ranking:
            scores = self.vectors @ query_vectors[query]
            order = np.argsort(-scores, kind="stable")[:top_k]
            return Ranking(
                tuple(
                    RankedChunk(i + 1, *(getattr(self.ranked[j], f) for f in
                                         ("chunk_id", "document_id", "edition_id", "spans")))
                    for i, j in enumerate(order)
                )
            )  # fmt: skip

        return rank

    def stats(self) -> dict[str, Any]:
        chars = [len(c.text) for c in self.all_chunks]
        return {
            "chunks": len(self.all_chunks),
            "eligible": len(self.chunks),
            "chars": _spread(chars),
            "input_tokens": _spread(self.input_tokens),
            "token_budget_violations": self.over_budget,
            "total_chars": sum(chars),
            "vector_bytes": int(self.vectors.nbytes),
            "embed_seconds": round(self.embed_seconds, 2),
            "embed_peak_mb": round(self.embed_peak_mb, 1),
        }

    def evidence_inputs(self) -> list[CollectionChunk]:
        return [
            CollectionChunk(c.chunk_id, c.ordinal, c.chunk_id in self.eligible_ids, c.text,
                            tuple(Interval(s.page_number, s.start, s.end) for s in c.source_spans))
            for c in self.all_chunks
        ]  # fmt: skip


def _collection_info(
    name: str, document, count: int, space_fingerprint: str
) -> CollectionInfo:
    return CollectionInfo(
        chunk_set_id=0,
        edition_id=document.edition_id,
        document_id=document.document_id,
        source_pdf_sha256=document.source_fingerprint.sha256,
        total_pages=document.total_pages,
        chunking_config_id=name,
        chunking_rules_version="offline",
        chunking_config={"name": name},
        contextual_rules_version="1",
        embedding_text_template="v1",
        checkpoint_sha256="0" * 64,
        chunked_source_sha256="0" * 64,
        verification="offline",
        space_fingerprint=space_fingerprint,
        chunk_count=count,
    )


def run(baseline_path: Path | None) -> dict[str, Any]:
    dataset, dataset_sha = load_development()
    if any(q.split != "development" for q in dataset.queries):
        raise EvaluationInputError("the pilot uses the development split only")
    service = EmbeddingService.load("bge-small", offline=True)
    segmented_path = PROCESSED / "atp-7-22-02.segmented.json"
    segmented_raw = read_bounded_bytes(segmented_path)
    segmented = load_segmented_json(segmented_path)
    if segmented.source.sha256 != dataset.sources[0].text_basis.sha256:
        raise EvaluationInputError(
            "the segmented checkpoint is not built from the dataset's text basis"
        )

    started = time.perf_counter()
    query_vectors = {q.query: service.embed_query(q.query) for q in dataset.queries}
    query_seconds = time.perf_counter() - started

    collections: dict[str, tuple[OfflineCollection, Any]] = {}
    for name in EXISTING:
        doc = load_contextual_json(PROCESSED / f"atp-7-22-02.{name}.contextual.json")
        collections[name] = (
            OfflineCollection(name, doc.chunks, service),
            doc.config.to_dict(),
        )
    plans = {}
    for config in PILOT_CONFIGS:
        doc, plan = semantic_document(
            segmented, hashlib.sha256(segmented_raw).hexdigest(), service, config
        )
        plans[config.name] = plan
        collections[config.name] = (
            OfflineCollection(config.name, doc.chunks, service),
            config.to_dict(),
        )

    results: dict[str, Any] = {}
    for name, (collection, config) in collections.items():
        if collection.over_budget:
            results[name] = {
                "config": config,
                "stats": collection.stats(),
                "skipped": f"{collection.over_budget} chunks exceed the "
                f"{service.seq_len}-token input limit; not embedded (no truncation)",
            }
            continue
        info = _collection_info(
            name, segmented.document, len(collection.all_chunks), service.fingerprint
        )
        check_identity(dataset, info)
        evidence = map_evidence(dataset, info, collection.evidence_inputs())
        ranker = collection.ranker(query_vectors)
        timings = []
        for q in dataset.queries:
            t = time.perf_counter()
            service.embed_query(q.query)
            ranker(q.query, 10)
            timings.append((time.perf_counter() - t) * 1000)
        tokens = {
            c.chunk_id: t
            for c, t in zip(collection.chunks, collection.input_tokens, strict=True)
        }
        chars = {c.chunk_id: len(c.text) for c in collection.chunks}
        entry: dict[str, Any] = {
            "config": config,
            "stats": collection.stats(),
            "text_agreement_checks": evidence.text_checks,
            "unresolved": dict(evidence.unresolved),
            "offline_query_ms": {
                "median": round(float(np.median(timings)), 2),
                "p95": round(float(np.percentile(timings, 95)), 2),
            },  # fmt: skip
        }
        if name in plans:
            plan = plans[name]
            entry["semantic"] = {
                "units": plan.units,
                "threshold": round(plan.threshold, 4),
                "boundary_seconds": round(plan.boundary_seconds, 2),
            }
        for k in KS:
            outcome = evaluate(dataset, ranker, evidence, k=k, depth=DEPTH)
            summary = summarize_run(outcome)
            summary["context"] = context_size(outcome, tokens, chars)
            entry[f"k{k}"] = summary
        results[name] = entry

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "story": "AFT-015 step 5",
        "dataset": {
            "dataset_id": dataset.dataset_id,
            "sha256": dataset_sha,
            "queries": len(dataset.queries),
        },
        "query_encoding_seconds_total": round(query_seconds, 2),
        "collections": results,
    }
    if baseline_path is not None:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        offline = results["recursive-1000"]["k5"]["per_query"]
        same = [
            q["query_id"]
            for q in baseline["queries"]
            if offline[q["query_id"]]["retrieved"] == q["retrieved"]
        ]
        report["parity"] = {
            "baseline_generated_at": baseline["generated_at"],
            "identical_top5": len(same),
            "queries": len(baseline["queries"]),
            "aggregate_identical": all(
                results["recursive-1000"]["k5"]["aggregate"][m]
                == baseline["aggregate"][m]
                for m in baseline["aggregate"]
            ),
        }
    return report


def render(report: Mapping[str, Any]) -> str:
    def f(v: Any) -> str:
        return "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)

    cols = report["collections"]
    lines = ["# Chunking pilot (AFT-015 step 5)", "",
             f"Generated {report['generated_at']}; development split only; offline exact "
             "cosine search over in-memory vectors (no PostgreSQL writes).", "",
             f"Offline recursive parity with the PostgreSQL baseline: {report.get('parity', 'not checked')}",
             "", "## Collections", "",
             "| Collection | Chunks | Chars median / p95 / max | Input tokens median / p95 / max | "
             "Budget violations | Embed s | Boundary s | Units | Threshold |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, c in cols.items():
        s, sem = c["stats"], c.get("semantic", {})
        if "skipped" in c:
            lines.append(
                f"| {name} | {s['chunks']} | skipped: {c['skipped']} | | | | | | |"
            )
            continue
        lines.append(
            f"| {name} | {s['chunks']} | {s['chars']['median']} / {s['chars']['p95']} / {s['chars']['max']} | "
            f"{s['input_tokens']['median']} / {s['input_tokens']['p95']} / {s['input_tokens']['max']} | "
            f"{s['token_budget_violations']} | {s['embed_seconds']} | {sem.get('boundary_seconds', '-')} | "
            f"{sem.get('units', '-')} | {sem.get('threshold', '-')} |"
        )
    for k in KS:
        lines += ["", f"## Quality at K={k}", "",
                  "| Collection | P@K | Hit | MRR | Req. recall | Coverage | Req. satisfied | Complete | "
                  "Hard complete | Supporting | BGE tokens median |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for name, c in cols.items():
            if "skipped" in c:
                continue
            a = c[f"k{k}"]["aggregate"]
            hard = c[f"k{k}"]["by_difficulty"].get("hard", {}).get("evidence_complete")
            lines.append(
                f"| {name} | {f(a['precision'])} | {f(a['hit'])} | {f(a['mrr'])} | "
                f"{f(a['requirement_recall'])} | {f(a['essential_coverage'])} | "
                f"{f(a['requirement_satisfaction'])} | {f(a['evidence_complete'])} | {f(hard)} | "
                f"{f(a['supporting_coverage'])} | {c[f'k{k}']['context']['bge_tokens']['median']} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.evaluation.chunking_pilot")
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=REPO / "reports" / "evaluation")
    args = parser.parse_args(argv)
    report = run(args.baseline)
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    name = f"chunking-pilot-{report['dataset']['dataset_id']}-{stamp}"
    (args.out / f"{name}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / f"{name}.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    print(f"Wrote {args.out / name}.{{json,md}}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
