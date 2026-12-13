"""Run the embedding experiment matrix and build its report (AFT-010).

Model libraries are imported lazily inside ``load_model``, after offline mode
is applied. Everything else works on a ``LoadedModel``, so tests use a fake
encoder and never download weights.

The report holds ids, section ids, counts, metrics and timings: never chunk
text, embedding inputs or vectors.
"""

import contextlib
import hashlib
import importlib.metadata
import logging
import os
import platform
import resource
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from backend.embedding_experiments.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DEVICE,
    INPUT_MODES,
    MODELS,
    NORMALIZE_EMBEDDINGS,
    ExperimentConfigError,
    ModelSpec,
    RunSpec,
    validate_run,
    validate_spec,
)
from backend.embedding_experiments.inputs import (
    NORMALIZATION_RULE,
    NORMALIZATION_VERSION,
    count_tokens,
    map_normalized_offset,
    normalize_embedding_text,
    oversized,
    prepare_inputs,
    token_stats,
)
from backend.embedding_experiments.retrieval import (
    Collection,
    CollectionFingerprint,
    EvalQuery,
    ModelSignature,
    QuerySetError,
    QueryVector,
    check_labels,
    evidence_coverage,
    first_rank,
    ids_fingerprint,
    is_identity_hit,
    load_query_set,
    metrics,
    search,
)
from backend.ingestion.chunking_strategies import config_id
from backend.ingestion.cleaning import read_bounded_bytes
from backend.ingestion.contextual import ContextualChunk, ContextualDocument
from backend.ingestion.pdf_extractor import parse_checkpoint_json

logger = logging.getLogger(__name__)

REPORT_SCHEMA_VERSION = "aft-010-embedding-report/2"
# Earlier report versions that --overwrite may still replace.
REPLACEABLE_REPORT_SCHEMAS = ("aft-010-embedding-report/1", REPORT_SCHEMA_VERSION)
QUERY_WARMUP = 2
DOCUMENT_WARMUP_BATCHES = 1
PACKAGE_QUERY_SET = Path(__file__).with_name("queries.v1.json")


# --- inputs --------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Checkpoint:
    path: Path
    sha256: str
    document: ContextualDocument

    @property
    def strategy(self) -> str:
        return self.document.config.strategy

    @property
    def config_id(self) -> str:
        return config_id(self.document.config.to_dict())

    @property
    def chunk_ids(self) -> tuple[str, ...]:
        return tuple(c.chunk_id for c in self.document.chunks)


def load_checkpoint(path: str | Path) -> Checkpoint:
    """Read, hash and fully validate a contextual checkpoint (schema 2.5).

    The hash is of the exact bytes that are parsed. Validation is AFT-009's
    own, including the text and embedding-text hashes of every chunk.

    Raises:
        OSError, InvalidExtractionFileError: Unreadable or not valid 2.5.
    """
    raw = read_bounded_bytes(path)
    document = ContextualDocument.from_dict(parse_checkpoint_json(raw, str(path)))
    return Checkpoint(Path(path), hashlib.sha256(raw).hexdigest(), document)


# --- models --------------------------------------------------------------------


@dataclass(slots=True)
class LoadedModel:
    """A loaded encoder and what was verified about it."""

    spec: ModelSpec
    model: Any  # encode_document / encode_query / max_seq_length / tokenizer
    tokenizer_name: str
    vocab_size: int
    do_lower_case: bool
    max_position_embeddings: int
    dimensions: int
    load_seconds: float

    def signature(self, seq_len: int) -> ModelSignature:
        return ModelSignature(
            model_id=self.spec.model_id,
            revision=self.spec.revision,
            seq_len=seq_len,
            tokenizer=self.tokenizer_name,
            do_lower_case=self.do_lower_case,
            query_prompt=self.spec.query_prompt,
            document_prompt=self.spec.document_prompt,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
            dimensions=self.dimensions,
            dtype="float32",
        )


def apply_offline_mode() -> None:
    """Forbid Hub network access; must run before any Hugging Face import.

    Raises:
        RuntimeError: huggingface_hub was already imported in online mode,
            so setting the variables now would have no effect.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if "huggingface_hub" in sys.modules:
        from huggingface_hub import constants

        if not constants.HF_HUB_OFFLINE:
            raise RuntimeError(
                "offline mode requested after huggingface_hub was imported online"
            )


def check_architecture(spec: ModelSpec, max_positions: int, dimensions: int) -> None:
    """The loaded model must match its pinned spec.

    Raises:
        ExperimentConfigError: Dimension or position limit differs.
    """
    if dimensions != spec.dimensions or max_positions != spec.max_position_embeddings:
        raise ExperimentConfigError(
            f"{spec.model_id}@{spec.revision[:12]}: loaded model has "
            f"{dimensions} dimensions and {max_positions} positions; expected "
            f"{spec.dimensions} and {spec.max_position_embeddings}"
        )


def load_model(spec: ModelSpec, *, offline: bool) -> LoadedModel:
    """Load a pinned model on CPU: no remote code, safetensors weights only."""
    validate_spec(spec)
    start = time.perf_counter()
    from sentence_transformers import SentenceTransformer  # lazy: heavy import

    model = SentenceTransformer(
        spec.model_id,
        revision=spec.revision,
        device=DEFAULT_DEVICE,
        trust_remote_code=False,
        local_files_only=offline,
        model_kwargs={"use_safetensors": True},
    )
    seconds = time.perf_counter() - start
    transformer = model[0]
    max_positions = int(transformer.auto_model.config.max_position_embeddings)
    dimensions = int(model.get_embedding_dimension())
    check_architecture(spec, max_positions, dimensions)
    tokenizer = model.tokenizer
    return LoadedModel(
        spec=spec,
        model=model,
        tokenizer_name=type(tokenizer).__name__,
        vocab_size=len(tokenizer),
        do_lower_case=bool(getattr(transformer, "do_lower_case", False)),
        max_position_embeddings=max_positions,
        dimensions=dimensions,
        load_seconds=seconds,
    )


ModelLoader = Callable[..., LoadedModel]


# --- measurements --------------------------------------------------------------


def _ms_summary(samples: Sequence[float], warmup: int, repeats: int) -> dict[str, Any]:
    array = np.asarray(samples) * 1000
    return {
        "median_ms": round(float(np.median(array)), 3),
        "p95_ms": round(float(np.percentile(array, 95)), 3),
        "samples": len(samples),
        "warmup_per_query": warmup,
        "repeats_per_query": repeats,
    }


def peak_rss_mib() -> float:
    """The process's peak resident memory so far (Linux reports KiB)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / 1024 if sys.platform != "darwin" else peak / 1024**2, 1)


def _texts_for_tokens(texts: Sequence[str], prompt: str) -> list[str]:
    return [prompt + t for t in texts] if prompt else list(texts)


# --- the run -------------------------------------------------------------------


def _rate(values: Sequence[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def answer_visibility(
    loaded: LoadedModel,
    chunk: ContextualChunk,
    input_mode: str,
    input_text: str,
    answer_end: int,
    seq_len: int,
    input_tokens: int,
) -> dict[str, Any]:
    """Did the token covering the end of the answer survive truncation?

    ``answer_end`` is an offset in the chunk text. The chunk text is the tail
    of the raw and contextual inputs, so its offset there is known; in
    normalized mode it is mapped through the normalization
    (``map_normalized_offset``). The complete input, prompt included, is then
    tokenized twice the way the encoder does it (special tokens; once without
    and once with truncation to ``seq_len``), with the tokenizer's offset
    mapping. The token covering the last answer character is found in the
    full tokenization, and the answer is visible only if that same token is
    among the tokens kept by truncation, whichever side truncation removes.
    Anything that cannot be determined reliably is reported as unknown
    (``visible_to_model: None``) with a reason; it is never counted as visible.
    """
    row: dict[str, Any] = {
        "answer_end_offset_chunk": answer_end,
        "answer_end_offset_original_input": None,
        "answer_end_offset_embedding_input": None,
        "normalization_changed_offset": False,
        "answer_end_token": None,
        "input_tokens": input_tokens,
        "seq_len": seq_len,
        "visible_to_model": None,
    }

    def unknown(reason: str) -> dict[str, Any]:
        return row | {"reason": reason}

    base = chunk.text if input_mode == "raw" else chunk.embedding_text
    if not base.endswith(chunk.text) or answer_end > len(chunk.text):
        return unknown("the chunk text is not the tail of the embedding text")
    original = len(base) - len(chunk.text) + answer_end
    row["answer_end_offset_original_input"] = original
    if input_mode == "normalized":
        if normalize_embedding_text(base, chunk.content_class) != input_text:
            return unknown("the input is not the normalization of the embedding text")
        mapped = map_normalized_offset(base, chunk.content_class, original)
    elif base != input_text:
        return unknown("the input is not the expected embedding text")
    else:
        mapped = original
    row["answer_end_offset_embedding_input"] = mapped
    row["normalization_changed_offset"] = mapped != original

    prompt = loaded.spec.document_prompt
    full = prompt + input_text  # how the encoder applies a prompt
    end = len(prompt) + len(input_text[:mapped].rstrip())
    if end <= len(prompt):
        return unknown("no answer text before the offset")
    tokenizer = loaded.model.tokenizer
    if not getattr(tokenizer, "is_fast", False):
        return unknown("the tokenizer provides no offset mapping")
    try:
        whole = tokenizer(
            full,
            add_special_tokens=True,
            truncation=False,
            return_offsets_mapping=True,
        )["offset_mapping"]
        kept = tokenizer(
            full,
            add_special_tokens=True,
            truncation=True,
            max_length=seq_len,
            return_offsets_mapping=True,
        )["offset_mapping"]
    except (KeyError, TypeError, ValueError, NotImplementedError) as error:
        return unknown(f"offset mapping unavailable ({type(error).__name__})")
    whole = [tuple(o) for o in whole]
    kept = {tuple(o) for o in kept if o[1] > o[0]}  # content tokens only
    if len(whole) != input_tokens:
        return unknown("the token count differs from the token analysis")
    covering = [i for i, (s, e) in enumerate(whole) if e > s and s < end <= e]
    if not covering:
        return unknown("no token covers the end of the answer")
    index = covering[-1]
    row["answer_end_token"] = index + 1  # 1-based, special tokens included
    row["visible_to_model"] = whole[index] in kept
    return row


def visibility_counts(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    """How many answer ends were checked, visible, cut, or unknown."""
    values = [r["visible_to_model"] for r in rows]
    return {
        "checked": len(values),
        "visible": sum(v is True for v in values),
        "not_visible": sum(v is False for v in values),
        "unknown": sum(v is None for v in values),
    }


def analyze_tokens(
    loaded: LoadedModel, checkpoints: Sequence[Checkpoint], limits: Sequence[int]
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], list[int]]]:
    """Token analysis for every input mode of every checkpoint, for one model."""
    rows, cache = [], {}
    prompt = loaded.spec.document_prompt
    for cp in checkpoints:
        classes = [c.content_class for c in cp.document.chunks]
        totals = {}
        for mode in INPUT_MODES:
            texts = prepare_inputs(cp.document.chunks, mode)
            counts = count_tokens(
                loaded.model.tokenizer, _texts_for_tokens(texts, prompt)
            )
            cache[(cp.strategy, mode)] = counts
            totals[mode] = sum(counts)
            rows.append(
                {
                    "model": loaded.spec.key,
                    "strategy": cp.strategy,
                    "input_mode": mode,
                    **token_stats(counts, classes, limits),
                }
            )
        saved = totals["contextual"] - totals["normalized"]
        rows.append(
            {
                "model": loaded.spec.key,
                "strategy": cp.strategy,
                "normalization_savings": {
                    "contextual_total": totals["contextual"],
                    "normalized_total": totals["normalized"],
                    "saved": saved,
                    "saved_pct": round(saved / totals["contextual"] * 100, 2),
                },
            }
        )
    return rows, cache


def _execute(
    run: RunSpec,
    loaded: LoadedModel,
    cp: Checkpoint,
    counts: list[int],
    queries: Sequence[EvalQuery],
    *,
    query_repeats: int,
    rank_repeats: int,
) -> tuple[dict[str, Any], np.ndarray | None]:
    chunks = cp.document.chunks
    too_long = oversized(cp.chunk_ids, counts, run.seq_len)
    truncation = {
        "policy": run.truncation,
        "oversized_chunks": len(too_long),
        "discarded_tokens": sum(o["discarded"] for o in too_long),
        "chunks": too_long,
    }
    if too_long and run.truncation == "forbid":
        truncation["applied"] = False
        return {"status": "blocked", "truncation": truncation}, None
    truncation["applied"] = bool(too_long)

    spec = loaded.spec
    texts = prepare_inputs(chunks, run.input_mode)
    model = loaded.model
    model.max_seq_length = run.seq_len
    encode_kwargs = {
        "prompt": spec.document_prompt,
        "batch_size": DEFAULT_BATCH_SIZE,
        "normalize_embeddings": NORMALIZE_EMBEDDINGS,
        "convert_to_numpy": True,
        "show_progress_bar": False,
    }
    model.encode_document(texts[:DEFAULT_BATCH_SIZE], **encode_kwargs)  # warm-up
    start = time.perf_counter()
    vectors = model.encode_document(texts, **encode_kwargs)
    encode_seconds = time.perf_counter() - start

    signature = loaded.signature(run.seq_len)
    fingerprint = CollectionFingerprint(
        model=signature,
        input_mode=run.input_mode,
        normalization_version=NORMALIZATION_VERSION
        if run.input_mode == "normalized"
        else "",
        checkpoint_sha256=cp.sha256,
        chunk_ids_sha256=ids_fingerprint(cp.chunk_ids),
        chunks=len(chunks),
    )
    collection = Collection(
        fingerprint, vectors, cp.chunk_ids, tuple(c.section_id for c in chunks)
    )

    per_query, query_times, rank_times = [], [], []
    identity_ranks, evidence_ranks = [], []
    completeness, contents_counts, contents_first = [], [], []
    index = {c: i for i, c in enumerate(cp.chunk_ids)}
    for q in queries:
        for _ in range(QUERY_WARMUP):
            model.encode_query(
                q.query,
                prompt=spec.query_prompt,
                normalize_embeddings=NORMALIZE_EMBEDDINGS,
                convert_to_numpy=True,
            )
        for _ in range(query_repeats):
            start = time.perf_counter()
            vector = model.encode_query(
                q.query,
                prompt=spec.query_prompt,
                normalize_embeddings=NORMALIZE_EMBEDDINGS,
                convert_to_numpy=True,
            )
            query_times.append(time.perf_counter() - start)
        query = QueryVector(signature, vector)
        for _ in range(rank_repeats):
            start = time.perf_counter()
            retrieved = search(collection, query)
            rank_times.append(time.perf_counter() - start)

        identity = first_rank(
            retrieved,
            lambda i, q=q: is_identity_hit(
                collection.section_ids[i], q.identity_sections
            ),
        )
        evidence_labels = q.groups_for(cp.config_id)
        any_evidence = frozenset().union(*evidence_labels)
        evidence = (
            first_rank(
                retrieved, lambda i, e=any_evidence: collection.chunk_ids[i] in e
            )
            if any_evidence
            else None
        )
        top_ids = [collection.chunk_ids[i] for i in retrieved]
        found, required = evidence_coverage(top_ids, evidence_labels)
        classes = [chunks[i].content_class for i in retrieved]
        identity_ranks.append(identity)
        if any_evidence:
            evidence_ranks.append(evidence)
            completeness.append((found == required, required > 1))
        contents = [r for r, c in enumerate(classes, 1) if c == "contents"]
        contents_counts.append(len(contents))
        if contents and (identity is None or contents[0] < identity):
            contents_first.append(q.id)
        per_query.append(
            {
                "id": q.id,
                "category": q.category,
                "identity_rank": identity,
                "evidence_labelled": bool(any_evidence),
                "evidence_rank": evidence,
                "evidence_groups_required": required,
                "evidence_groups_found": found,
                "evidence_complete": found == required if any_evidence else None,
                "answer_visibility": [
                    answer_visibility(
                        loaded,
                        chunks[index[c]],
                        run.input_mode,
                        texts[index[c]],
                        offset,
                        run.seq_len,
                        counts[index[c]],
                    )
                    | {
                        "chunk_id": c,
                        "retrieved_rank": top_ids.index(c) + 1
                        if c in top_ids
                        else None,
                    }
                    for c, offset in sorted(q.answer_end_offsets.items())
                    if c in index
                ],
                "top5_section_ids": [collection.section_ids[i] for i in retrieved],
                "top5_chunk_ids": top_ids,
                "top5_content_classes": classes,
            }
        )

    multi = [complete for complete, is_multi in completeness if is_multi]
    result = {
        "status": "ok",
        "truncation": truncation,
        "fingerprint": fingerprint.to_dict(),
        "embeddings": {
            "shape": list(vectors.shape),
            "dtype": str(vectors.dtype),
            "bytes": int(vectors.nbytes),
            "checks": ["shape", "dtype", "finite", "unit-norm", "id-alignment"],
        },
        "retrieval": {
            "exercise_identity": metrics(identity_ranks),
            "answer_evidence": {
                **metrics(evidence_ranks),
                "unlabelled_queries": len(queries) - len(evidence_ranks),
                "note": "any labelled evidence chunk in the top 5",
            },
            "answer_visibility": visibility_counts(
                [v for q in per_query for v in q["answer_visibility"]]
            ),
            "evidence_completeness": {
                "queries": len(completeness),
                "complete@5": _rate([c for c, _ in completeness]),
                "multi_group_queries": len(multi),
                "multi_group_complete@5": _rate(multi),
                "note": "every required evidence group found in the top 5",
            },
            "contents_interference": {
                "mean_contents_chunks_in_top5": round(
                    sum(contents_counts) / len(queries), 2
                ),
                "queries_with_contents_in_top5": sum(1 for n in contents_counts if n),
                "queries_with_contents_above_identity_hit": contents_first,
            },
            "per_query": per_query,
        },
        "performance": {
            "note": "single run on a shared laptop CPU; not a reliable comparison",
            "document_encode": {
                "seconds": round(encode_seconds, 3),
                "chunks_per_second": round(len(chunks) / encode_seconds, 2),
                "warmup_batches": DOCUMENT_WARMUP_BATCHES,
                "repeats": 1,
            },
            "query_encode": _ms_summary(query_times, QUERY_WARMUP, query_repeats),
            "ranking": _ms_summary(rank_times, 0, rank_repeats),
            "process_peak_rss_mib": peak_rss_mib(),
            "process_peak_rss_note": "process high-water mark, not per-model memory",
        },
    }
    return result, vectors


def run_experiments(
    checkpoint_paths: Sequence[str | Path],
    runs: Sequence[RunSpec],
    *,
    queries_path: str | Path = PACKAGE_QUERY_SET,
    offline: bool = False,
    loader: ModelLoader = load_model,
    encode: bool = True,
    query_repeats: int = 20,
    rank_repeats: int = 100,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Validate everything, analyse tokens, run the matrix; return the report.

    Returns:
        The report, and the vectors of each successful run by run id.

    Raises:
        ExperimentConfigError, QuerySetError, EmbeddingValidationError,
        IncompatibleEmbeddingsError, OSError, InvalidExtractionFileError.
    """
    if not runs:
        raise ExperimentConfigError("no runs selected: the experiment matrix is empty")
    warnings = {r.run_id: validate_run(r) for r in runs}
    if len({r.run_id for r in runs}) != len(runs):
        raise ExperimentConfigError("duplicate run ids")
    checkpoints = [load_checkpoint(p) for p in checkpoint_paths]
    by_strategy = {cp.strategy: cp for cp in checkpoints}
    if len(by_strategy) != len(checkpoints):
        raise ExperimentConfigError("two checkpoints use the same chunking strategy")
    queries: tuple[EvalQuery, ...] = ()
    query_set = None
    if encode:  # token analysis alone needs no query set
        queries, query_version, query_sha = load_query_set(queries_path)
        # Every checkpoint is checked before any model is loaded, and all
        # problems are reported together.
        problems = []
        for cp in checkpoints:
            sections = {c.section_id for c in cp.document.chunks}
            chars = {c.chunk_id: len(c.text) for c in cp.document.chunks}
            problems += [
                f"{cp.path.name}: {p}"
                for p in check_labels(queries, sections, chars, cp.config_id)
            ]
        if problems:
            raise QuerySetError("labels incompatible: " + "; ".join(problems))
        query_set = {
            "version": query_version,
            "sha256": query_sha,
            "queries": len(queries),
        }

    models_used = list(dict.fromkeys(r.model for r in runs))
    report_models, token_rows, results, vectors_by_run = {}, [], {}, {}
    for key in models_used:
        spec = MODELS[key]
        loaded = loader(spec, offline=offline)
        limits = {spec.default_seq_len} | {r.seq_len for r in runs if r.model == key}
        rows, counts = analyze_tokens(loaded, checkpoints, sorted(limits))
        token_rows.extend(rows)
        report_models[key] = {
            "model_id": spec.model_id,
            "revision": spec.revision,
            "license": spec.license,
            "license_source": spec.license_source,
            "dimensions": loaded.dimensions,
            "max_position_embeddings": loaded.max_position_embeddings,
            "default_seq_len": spec.default_seq_len,
            "tokenizer": loaded.tokenizer_name,
            "vocab_size": loaded.vocab_size,
            "do_lower_case": loaded.do_lower_case,
            "query_prompt": spec.query_prompt,
            "document_prompt": spec.document_prompt,
            "device": DEFAULT_DEVICE,
            "batch_size": DEFAULT_BATCH_SIZE,
            "load_seconds": round(loaded.load_seconds, 3),
        }
        for run in (r for r in runs if r.model == key):
            entry = {"config": asdict(run), "warnings": warnings[run.run_id]}
            cp = by_strategy.get(run.strategy)
            if cp is None:
                entry.update(status="skipped", reason="no checkpoint for this strategy")
            elif not encode:
                entry.update(status="not-run", reason="token analysis only")
            else:
                outcome, vectors = _execute(
                    run,
                    loaded,
                    cp,
                    counts[(run.strategy, run.input_mode)],
                    queries,
                    query_repeats=query_repeats,
                    rank_repeats=rank_repeats,
                )
                entry.update(outcome)
                if vectors is not None:
                    vectors_by_run[run.run_id] = vectors
            entry["input_sha256"] = cp.sha256 if cp else None
            results[run.run_id] = entry
            logger.info("%s: %s", run.run_id, entry["status"])

    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "scope": (
            "exploratory: about 10 reviewed queries; exercise-identity and "
            "answer-evidence ranks only; not answer correctness or RAG accuracy"
        ),
        "inputs": [
            {
                "file": cp.path.name,
                "sha256": cp.sha256,
                "schema_version": "2.5",
                "strategy": cp.strategy,
                "chunker_config_id": cp.config_id,
                "chunker_config": cp.document.config.to_dict(),
                "chunks": len(cp.document.chunks),
                "chunk_ids_sha256": ids_fingerprint(cp.chunk_ids),
            }
            for cp in checkpoints
        ],
        "query_set": query_set,
        "normalization": {"version": NORMALIZATION_VERSION, "rule": NORMALIZATION_RULE},
        "models": report_models,
        "token_analysis": token_rows,
        "runs": [results[r.run_id] for r in runs],
        "environment": environment(),
    }
    return report, vectors_by_run


def environment() -> dict[str, Any]:
    """Software and hardware the run used (varies between machines)."""
    versions = {}
    for name in (
        "sentence-transformers",
        "torch",
        "transformers",
        "tokenizers",
        "huggingface-hub",
        "safetensors",
        "numpy",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    cpu = platform.processor() or None
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    torch_info = {}
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        torch_info = {
            "cuda_build": torch.version.cuda,
            "threads": torch.get_num_threads(),
        }
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "memory_gib": _memory_gib(),
        "versions": versions,
        "torch": torch_info,
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE") == "1",
    }


def _memory_gib() -> float | None:
    try:
        return round(
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1
        )
    except (ValueError, OSError, AttributeError):
        return None
