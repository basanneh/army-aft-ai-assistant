"""AFT-040 command line: judge calibration and the baseline RAG evaluation.

Usage (from ``backend/``, with the PG* and AFT_* variables of the API)::

    python -m backend.evaluation.rag_baseline labels --out labels.json
    python -m backend.evaluation.rag_baseline freeze --labels labels.json \\
        --labelled-by reviewer-01 --out labels.frozen.json
    python -m backend.evaluation.rag_baseline calibrate --provider mock \\
        --frozen-labels labels.frozen.json --annotation-source human
    python -m backend.evaluation.rag_baseline run --provider mock

``labels``, ``freeze``, ``calibrate`` and ``replay`` need no database or
embedding model. ``replay --log <run>.jsonl`` applies the current validation and
metrics to saved judge replies. It makes no calls and never writes to the log.

``--provider`` is required: nothing chooses or falls back to a mock.
``--provider claude`` makes **paid** calls. It also needs
``--approve-paid-calls`` and every limit, none of which has a default, and
refuses limits above the approved planning ceiling. Each limit covers the
whole run, including sessions continued with ``--resume``.

``run`` evaluates the development questions with the API's own settings. There
is no option for another split. ``--max-questions 3`` is the pilot; resuming
its log afterwards continues with the remaining questions.

A database failure or an explicit provider refusal (credentials, billing, spend
or rate limit) stops the run and leaves the question open. Resume it once the
cause is fixed. A refused request still counts as a call, so finishing may need a
higher call limit, which you must give yourself. When a run is resumed, the
ceiling for calls is higher by the number of refused calls in its log. The cost
ceiling never changes.

Exit codes: 0 finished; 1 configuration, data, database or model error; 2 bad
arguments; 3 stopped early with a partial report.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import psycopg

from backend.api.observability import protect_sdk_logs
from backend.api.settings import (
    DEFAULT_API_TOP_K,
    DEFAULT_MAX_CONTEXT_CHARS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_RETRIEVAL_STRATEGY,
    PROMPT_VERSION,
    ApiConfigError,
    ApiSettings,
)
from backend.database import DatabaseConfigError, DatabaseConnectionError, connect
from backend.embeddings import EmbeddingConfigError, EmbeddingService, ModelLoadError
from backend.evaluation.budget import (
    FREE,
    MODEL_PRICES,
    BudgetExceededError,
    Ledger,
    Limits,
    MeteredProvider,
    refusal,
)
from backend.evaluation.golden import GoldenDataset, GoldenDatasetError
from backend.evaluation.judge import (
    JUDGE_MAX_TOKENS,
    JUDGE_MODEL,
    JUDGE_TIMEOUT_SECONDS,
    Judge,
    Judgment,
    judge_identity,
)
from backend.evaluation.judge_calibration import (
    ANNOTATION_SOURCES,
    CalibrationError,
    agreement,
    freeze_labels,
    judge_labels,
    label_template,
    load_calibration,
    load_frozen_labels,
)
from backend.evaluation.mapping import (
    CollectionCompatibilityError,
    check_identity,
    load_chunks,
    map_evidence,
    resolve_collection,
)
from backend.evaluation.metrics import EvaluationInputError
from backend.evaluation.rag_metrics import METRICS_VERSION
from backend.evaluation.rag_replay import render_replay, replay
from backend.evaluation.rag_report import (
    build_baseline_report,
    build_calibration_report,
    render_baseline,
    render_calibration,
    write_report,
)
from backend.evaluation.rag_runner import (
    MAX_CONSECUTIVE_PROVIDER_FAILURES,
    BaselineRunner,
    judge_case,
    require_development,
)
from backend.evaluation.rag_simulation import SimulatedJudge, simulated_generator
from backend.evaluation.run_log import RunLog, RunLogError
from backend.evaluation.splits import load_development
from backend.ingestion.chunking_strategies import ChunkingConfig
from backend.ingestion.pdf_extractor import write_json_atomic
from backend.ingestion.schema import bounded_text
from backend.llm import (
    CLAUDE_MODELS,
    DEFAULT_CLAUDE_MODEL,
    ClaudeProvider,
    LLMProvider,
    ProviderError,
)
from backend.prompts import DEFAULT_PROMPT_REGISTRY, GROUNDED_ANSWER
from backend.retrieval import RetrievalError, SemanticRetriever

logger = logging.getLogger("backend.evaluation.rag_baseline")

REPO = Path(__file__).resolve().parents[4]
DEFAULT_OUT = REPO / "reports" / "evaluation"
DEVELOPMENT_SHA256 = "b4f667ec9d67eca4dd8b63d1747d20238dbc2c0f5205569a808a465930741217"
CHUNKING = ChunkingConfig(strategy="recursive", chunk_size=1000, overlap=0)
CEILING = Limits(Decimal("4.50"), max_generator_calls=30, max_judge_calls=30)
"""Planning ceiling approved for AFT-040. It covers calibration and baseline
*together*; one command can only check its own run, so split it between them."""
MAX_CALIBRATION_CALLS = 12

_EXPECTED = (
    ApiConfigError,
    BudgetExceededError,
    CalibrationError,
    CollectionCompatibilityError,
    DatabaseConfigError,
    DatabaseConnectionError,
    EmbeddingConfigError,
    EvaluationInputError,
    GoldenDatasetError,
    ModelLoadError,
    OSError,
    ProviderError,
    RetrievalError,
    RunLogError,
    psycopg.Error,
)


def development() -> tuple[GoldenDataset, str]:
    """The frozen development dataset, by content. Never the holdout."""
    dataset, sha256 = load_development()
    if sha256 != DEVELOPMENT_SHA256:
        raise EvaluationInputError("the development dataset is not the frozen v1 file")
    require_development(dataset)
    return dataset, sha256


def baseline_settings() -> ApiSettings:
    """The API's settings, which must be the approved baseline values."""
    settings = ApiSettings.from_env()
    wanted = {
        "AFT_RETRIEVAL_STRATEGY": (
            settings.retrieval_strategy,
            DEFAULT_RETRIEVAL_STRATEGY,
        ),
        "AFT_TOP_K": (settings.top_k, DEFAULT_API_TOP_K),
        "AFT_MAX_CONTEXT_CHARS": (
            settings.max_context_chars,
            DEFAULT_MAX_CONTEXT_CHARS,
        ),
        "AFT_MAX_OUTPUT_TOKENS": (
            settings.max_output_tokens,
            DEFAULT_MAX_OUTPUT_TOKENS,
        ),
    }
    changed = [name for name, (actual, default) in wanted.items() if actual != default]
    if changed:
        raise EvaluationInputError(
            f"not the baseline configuration: unset {', '.join(changed)}"
        )
    return settings


# --- providers and limits ----------------------------------------------------------


@contextmanager
def providers(kind: str, *, generator: bool):
    """(generator, judge). Claude clients are created here and closed here."""
    if kind == "mock":
        yield (simulated_generator() if generator else None), SimulatedJudge()
        return
    protect_sdk_logs()
    opened: list[ClaudeProvider] = []
    try:
        if generator:
            opened.append(ClaudeProvider.from_env())
        opened.append(
            ClaudeProvider.from_env(model=JUDGE_MODEL, timeout=JUDGE_TIMEOUT_SECONDS)
        )
        yield (opened[0] if generator else None), opened[-1]
    finally:
        for provider in opened:
            provider.close()


def _limits(args: argparse.Namespace, *, generator: bool, items: int) -> Limits:
    if args.provider == "mock":
        return Limits(Decimal(0), items if generator else 0, items)
    return Limits(
        args.max_cost_usd,
        args.max_generator_calls if generator else 0,
        args.max_judge_calls,
    )


def _check_paid_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace, *, generator: bool
) -> None:
    names = ["max_cost_usd", "max_judge_calls"]
    names += ["max_generator_calls"] if generator else []
    given = {n: getattr(args, n) for n in names}
    if args.provider == "mock":
        if args.approve_paid_calls or any(v is not None for v in given.values()):
            parser.error("paid-call options do not apply to --provider mock")
        return
    missing = [f"--{n.replace('_', '-')}" for n, v in given.items() if v is None]
    if not args.approve_paid_calls:
        missing.insert(0, "--approve-paid-calls")
    if missing:
        parser.error(
            f"--provider claude makes paid calls and needs {', '.join(missing)}"
        )
    judge_calls = CEILING.max_judge_calls if generator else MAX_CALIBRATION_CALLS
    generator_calls = CEILING.max_generator_calls
    if args.resume is not None:
        refused = RunLog.load(args.resume).ledger(CEILING).rejected
        judge_calls += refused["judge"]
        generator_calls += refused["generator"]
    if (
        given["max_cost_usd"] > CEILING.max_usd
        or given["max_judge_calls"] > judge_calls
        or given.get("max_generator_calls", 0) > generator_calls
    ):
        parser.error("a limit is above the approved AFT-040 planning ceiling")


def _meter(
    inner: LLMProvider, role: str, kind: str, ledger: Ledger, log: RunLog
) -> MeteredProvider:
    model = JUDGE_MODEL if role == "judge" else DEFAULT_CLAUDE_MODEL
    return MeteredProvider(
        inner,
        role=role,
        price=FREE if kind == "mock" else MODEL_PRICES[model],
        ledger=ledger,
        record=log.append,
    )


def _judge_config(kind: str) -> dict[str, Any]:
    caps = CLAUDE_MODELS[JUDGE_MODEL]
    return {
        "provider": kind,
        "model": JUDGE_MODEL if kind == "claude" else "simulated-judge",
        "thinking": caps.thinking_type if kind == "claude" else None,
        "effort": caps.effort if kind == "claude" else None,
        "max_output_tokens": JUDGE_MAX_TOKENS,
        **judge_identity(),
    }


def _open_log(
    args: argparse.Namespace, *, kind: str, prefix: str, config: Mapping[str, Any]
) -> RunLog:
    if args.resume is not None:
        return RunLog.resume(args.resume, kind=kind, config=config)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return RunLog.create(
        args.out / f"{prefix}-{args.provider}-{stamp}.jsonl", kind=kind, config=config
    )


# --- baseline ------------------------------------------------------------------------


def baseline_config(
    *,
    kind: str,
    dataset: GoldenDataset,
    sha256: str,
    settings: ApiSettings,
    collection: Mapping[str, Any],
    embedding: Mapping[str, Any],
) -> dict[str, Any]:
    """Everything that identifies the run; resuming needs an exact match."""
    prompt = DEFAULT_PROMPT_REGISTRY.get(GROUNDED_ANSWER, PROMPT_VERSION)
    prompt_text = f"{prompt.system_template}\0{prompt.user_template}"
    return {
        "simulated": kind == "mock",
        "metrics_version": METRICS_VERSION,
        "dataset": {
            "dataset_id": dataset.dataset_id,
            "sha256": sha256,
            "split": "development",
            "query_ids": [q.query_id for q in dataset.queries],
        },
        "collection": dict(collection),
        "embedding": dict(embedding),
        "retrieval": {
            "method": "exact cosine distance (AFT-014 SemanticRetriever)",
            "top_k": settings.top_k,
            "filters": None,
        },
        "generation": {
            "provider": kind,
            "model": DEFAULT_CLAUDE_MODEL if kind == "claude" else "mock-model",
            "prompt": f"{GROUNDED_ANSWER}@{PROMPT_VERSION}",
            "prompt_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
            "thinking": CLAUDE_MODELS[DEFAULT_CLAUDE_MODEL].thinking_type
            if kind == "claude"
            else None,
            "max_context_chars": settings.max_context_chars,
            "max_output_tokens": settings.max_output_tokens,
        },
        "judge": _judge_config(kind),
    }


def run_baseline(
    args: argparse.Namespace,
    *,
    load_embeddings: Callable[[], EmbeddingService] = EmbeddingService.load,
) -> int:
    settings = baseline_settings()
    dataset, sha256 = development()
    with providers(args.provider, generator=True) as (generator, judge):
        service = load_embeddings()
        if service.fingerprint != settings.space_fingerprint:
            raise EvaluationInputError(
                "AFT_EMBEDDING_FINGERPRINT is not the loaded model's space"
            )
        with connect() as conn:
            conn.autocommit = True
            collection = resolve_collection(
                conn,
                edition_id=dataset.sources[0].edition_id,
                chunking=CHUNKING,
                space_fingerprint=service.fingerprint,
            )
            check_identity(dataset, collection)
            if collection.chunk_set_id != settings.chunk_set_id:
                raise EvaluationInputError(
                    "AFT_CHUNK_SET_ID is not the dataset's baseline collection"
                )
            evidence = map_evidence(
                dataset, collection, load_chunks(conn, collection.chunk_set_id)
            )
        space = service.space
        config = baseline_config(
            kind=args.provider,
            dataset=dataset,
            sha256=sha256,
            settings=settings,
            collection=asdict(collection),
            embedding={
                "model_id": space.model_id,
                "revision": space.revision,
                "dimensions": space.dimensions,
                "seq_len": space.seq_len,
                "space_fingerprint": service.fingerprint,
            },
        )
        retriever = SemanticRetriever(service)
        # As at API startup: the first question should not pay for warm-up.
        retriever.search(settings.retrieval_request("startup check", top_k=1))

        log = _open_log(
            args,
            kind="baseline",
            prefix=f"rag-baseline-{dataset.dataset_id}",
            config=config,
        )
        limits = _limits(args, generator=True, items=len(dataset.queries))
        ledger = log.ledger(limits)
        log.append({"type": "session", "limits": limits.as_dict()})
        runner = BaselineRunner(
            dataset=dataset,
            evidence=evidence,
            retriever=retriever,
            generator=_meter(generator, "generator", args.provider, ledger, log),
            judge=_meter(judge, "judge", args.provider, ledger, log),
            requests={
                q.query_id: settings.retrieval_request(q.query) for q in dataset.queries
            },
            options=settings.rag_options(),
            log=log,
        )
        try:
            outcome = runner.run(max_questions=args.max_questions)
        finally:
            # Also after an unexpected error: what was measured stays readable.
            report = build_baseline_report(log, ledger)
            text = render_baseline(report)
            stem = write_report(args.out, log.path.stem, report, text)
            logger.info("wrote %s.{json,md}; run log %s", stem, log.path.name)
    print(text)
    return 0 if outcome.stopped is None else 3


# --- calibration ------------------------------------------------------------------------


def run_calibration(args: argparse.Namespace) -> int:
    dataset, sha256 = development()
    calibration = load_calibration(dataset, sha256)
    annotations = load_frozen_labels(args.frozen_labels, calibration)
    config = {
        "simulated": args.provider == "mock",
        "metrics_version": METRICS_VERSION,
        "calibration": {
            "calibration_id": calibration.calibration_id,
            "sha256": calibration.sha256,
            "development_sha256": sha256,
            "example_ids": list(calibration.cases),
        },
        "annotations": {
            "source": args.annotation_source,
            "sha256": annotations.labels_sha256,
            "labelled_by": annotations.labelled_by,
            "frozen_at": annotations.frozen_at,
        },
        "judge": _judge_config(args.provider),
    }
    with providers(args.provider, generator=False) as (_, inner):
        log = _open_log(
            args, kind="calibration", prefix="judge-calibration", config=config
        )
        limits = _limits(args, generator=False, items=len(calibration.cases))
        ledger = log.ledger(limits)
        log.append({"type": "session", "limits": limits.as_dict()})
        metered = _meter(inner, "judge", args.provider, ledger, log)
        try:
            stopped = _calibrate(calibration.cases, metered, log)
        finally:
            judged = {
                i: None
                if r["judgment"] is None
                else judge_labels(
                    Judgment.model_validate(r["judgment"]), calibration.cases[i]
                )
                for i, r in log.items("finished").items()
            }
            report = build_calibration_report(
                log, ledger, agreement(annotations.labels, judged)
            )
            text = render_calibration(report)
            stem = write_report(args.out, log.path.stem, report, text)
            logger.info("wrote %s.{json,md}; run log %s", stem, log.path.name)
    print(text)
    return 0 if stopped is None else 3


def _calibrate(
    cases: Mapping[str, Any], provider: MeteredProvider, log: RunLog
) -> str | None:
    judge = Judge(provider)
    failures = 0

    def interrupted(example_id: str) -> None:
        record = {"failure": "interrupted", "judgment": None}
        log.append({"type": "finished", "item": example_id, "record": record})

    for example_id in cases:
        if example_id in log.uncertain("judge") - set(log.items("finished")):
            interrupted(example_id)  # may have been billed; never repeated
    stop = None
    for example_id, case in cases.items():
        if example_id in log.items("finished"):
            continue
        provider.begin(example_id)
        try:
            record, error = judge_case(judge, provider, case)
        except BudgetExceededError as error:
            logger.warning("%s", error)  # says which limit
            stop = "budget_exhausted"
            break
        except KeyboardInterrupt:
            if example_id in log.uncertain("judge"):
                interrupted(example_id)
            stop = "interrupted"
            break
        if (stop := refusal(error)) is not None:
            log.attempt_failed(
                example_id, stage="judging", error=type(error).__name__, reason=stop
            )
            break
        reply = record.pop("reply")
        log.append(
            {
                "type": "finished",
                "item": example_id,
                "record": record,
                "judge_reply": reply,
            }
        )
        failures = failures + 1 if error is not None else 0
        if failures >= MAX_CONSECUTIVE_PROVIDER_FAILURES:
            stop = "repeated_provider_failures"
            break
    if stop is not None:
        log.append({"type": "stopped", "reason": stop})
    return stop


def write_labels(args: argparse.Namespace) -> int:
    dataset, sha256 = development()
    _new_file(args.out)
    write_json_atomic(label_template(load_calibration(dataset, sha256)), args.out)
    print(f"Fill in every null in {args.out}, then run the freeze command.")
    return 0


def write_frozen(args: argparse.Namespace) -> int:
    dataset, sha256 = development()
    _new_file(args.out)
    record = freeze_labels(
        args.labels.read_text(encoding="utf-8"),
        load_calibration(dataset, sha256),
        labelled_by=args.labelled_by,
    )
    write_json_atomic(record, args.out)
    print(f"Frozen labels {record['labels_sha256']} written to {args.out}.")
    return 0


def _new_file(path: Path) -> None:
    if path.exists():
        raise EvaluationInputError(
            "the output file already exists; choose another name"
        )


def run_replay(args: argparse.Namespace) -> int:
    dataset, sha256 = development()
    report = replay(args.log, dataset, sha256)
    text = render_replay(report)
    name = f"{args.log.stem}-replay-metrics-{METRICS_VERSION}"
    stem = write_report(args.out, name, report, text)
    logger.info("wrote %s.{json,md}; no calls were made", stem)
    print(text)
    return 0


# --- arguments ----------------------------------------------------------------------------


def _count(text: str) -> int:
    if not text.isascii() or not text.isdigit() or not 1 <= int(text) <= 1000:
        raise argparse.ArgumentTypeError("must be an integer in 1..1000")
    return int(text)


def _usd(text: str) -> Decimal:
    try:
        value = Decimal(text)
    except InvalidOperation:
        value = Decimal(-1)
    if not value.is_finite() or value <= 0:
        raise argparse.ArgumentTypeError("must be a positive amount in USD")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m backend.evaluation.rag_baseline")
    commands = parser.add_subparsers(dest="command", required=True)

    labels = commands.add_parser("labels", help="write the empty label file")
    labels.add_argument("--out", type=Path, required=True)
    freeze = commands.add_parser("freeze", help="validate and freeze completed labels")
    freeze.add_argument("--labels", type=Path, required=True)
    freeze.add_argument("--labelled-by", required=True)
    freeze.add_argument("--out", type=Path, required=True)

    again = commands.add_parser(
        "replay", help="score a finished run's saved judge replies again, offline"
    )
    again.add_argument("--log", type=Path, required=True, help="only read")
    again.add_argument("--out", type=Path, default=DEFAULT_OUT)

    for name, text in (
        ("calibrate", "compare the judge with frozen reference annotations"),
        ("run", "evaluate the development questions"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--provider", choices=("mock", "claude"), required=True)
        command.add_argument("--approve-paid-calls", action="store_true")
        command.add_argument("--max-cost-usd", type=_usd)
        command.add_argument("--max-judge-calls", type=_count)
        command.add_argument("--resume", type=Path, help="continue this run log")
        command.add_argument("--out", type=Path, default=DEFAULT_OUT)
        if name == "run":
            command.add_argument("--max-generator-calls", type=_count)
            command.add_argument(
                "--max-questions",
                type=_count,
                help="stop when this many questions of the run are finished",
            )
        else:
            command.add_argument("--frozen-labels", type=Path, required=True)
            command.add_argument(
                "--annotation-source",
                choices=tuple(ANNOTATION_SOURCES),
                required=True,
                help="who made the labels; stated in the report",
            )
    return parser


def _describe(error: BaseException) -> str:
    if isinstance(error, psycopg.Error):  # no server message or parameters
        return f"SQLSTATE {error.sqlstate}"
    if isinstance(error, OSError):
        return error.strerror or "file or system error"
    return bounded_text(str(error), 1000)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = _parser()
    args = parser.parse_args(argv)
    command = {
        "labels": write_labels,
        "freeze": write_frozen,
        "calibrate": run_calibration,
        "run": run_baseline,
        "replay": run_replay,
    }[args.command]
    try:
        if args.command in ("run", "calibrate"):
            _check_paid_arguments(parser, args, generator=args.command == "run")
        return command(args)
    except _EXPECTED as error:
        logger.error("%s: %s", type(error).__name__, _describe(error))
        return 1


if __name__ == "__main__":
    sys.exit(main())
