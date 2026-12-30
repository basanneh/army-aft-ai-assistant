"""Runs the production RAG pipeline over the development questions (AFT-040).

Each question goes through the unchanged :class:`~backend.rag.RagService` and
:func:`~backend.citations.resolve_citations`, exactly as the API uses them,
and then through the judge. A call that may have used the model is made once.
There is no retry, fallback or mock substitution.

Every attempted question ends with one recorded outcome; none disappears. The
log is written before and after every call, so an interrupted run can continue
without repeating a call that may have been billed.

A failure that is no result of the question itself (the database is down, or the
provider explicitly refused the request) stops the run and leaves the question
open: a later session tries it again, and keeps an answer it already has.

The generator never sees references: it is called by ``RagService``, which
receives the question and settings only. The holdout is refused before
anything runs, and this module has no way to load it.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from backend.citations import CitationError, CitedRagResult, resolve_citations
from backend.context import ContextAssemblyError
from backend.database import DatabaseConfigError, DatabaseConnectionError
from backend.embeddings import EmbeddingInputError
from backend.evaluation.budget import (
    BudgetExceededError,
    MeteredProvider,
    refusal,
    usage_dict,
)
from backend.evaluation.golden import GoldenDataset, GoldenQuery
from backend.evaluation.judge import (
    Judge,
    JudgeCase,
    build_case,
    is_canonical_abstention,
    judgment_counts,
    judgment_dict,
    quoted_share,
)
from backend.evaluation.mapping import EvidenceMap
from backend.evaluation.metrics import (
    EvaluationInputError,
    Interval,
    QueryMetrics,
    RankedChunk,
    evaluate_query,
)
from backend.evaluation.rag_metrics import (
    classify_outcome,
    failure_analysis,
    item_metrics,
    strict_success,
)
from backend.evaluation.run_log import RunLog
from backend.llm import ProviderError
from backend.prompts import PromptError
from backend.rag import RagOptions, RagResult, RagService
from backend.rag.service import Retriever
from backend.retrieval import (
    InvalidRetrievalRequestError,
    RetrievalError,
    RetrievalRequest,
    RetrievalResponse,
)

logger = logging.getLogger(__name__)

MAX_CONSECUTIVE_PROVIDER_FAILURES = 3

QUESTION_FAILURES = (EmbeddingInputError, InvalidRetrievalRequestError)
"""The question itself cannot be searched: a final result."""
RETRIEVAL_UNAVAILABLE = (RetrievalError, DatabaseConfigError, DatabaseConnectionError)
"""Database or collection errors. Every question uses the same ones, so they say
nothing about this question. Checked after :data:`QUESTION_FAILURES`."""
PIPELINE_FAILURES = (ContextAssemblyError, PromptError, CitationError)


class RecordingRetriever:
    """Passes searches through and keeps the last response, so retrieval can
    be measured even when a later stage fails."""

    def __init__(self, inner: Retriever) -> None:
        self._inner = inner
        self.last: RetrievalResponse | None = None

    def search(self, request: RetrievalRequest) -> RetrievalResponse:
        self.last = None
        self.last = self._inner.search(request)
        return self.last


@dataclass(frozen=True, slots=True)
class RunOutcome:
    stopped: str | None
    """Why the session ended early; ``None`` when nothing was left to do."""


def require_development(dataset: GoldenDataset) -> None:
    """Raises :class:`EvaluationInputError` for any non-development question."""
    if any(q.split != "development" for q in dataset.queries):
        raise EvaluationInputError(
            "AFT-040 evaluates development questions only; other splits are refused"
        )


def _ranking(chunks: Sequence[Any]) -> list[RankedChunk]:
    return [
        RankedChunk(
            rank=n,
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            edition_id=c.edition_id,
            spans=tuple(
                Interval(s.page_number, s.start, s.end) for s in c.source_spans
            ),
        )
        for n, c in enumerate(chunks, start=1)
    ]


def _evidence(metrics: QueryMetrics) -> dict[str, Any]:
    return {
        "evidence_complete": metrics.evidence_complete,
        "essential_coverage": metrics.essential_coverage,
        "requirement_recall": metrics.requirement_recall,
        "requirement_satisfaction": metrics.requirement_satisfaction,
        "satisfied": [r.requirement_id for r in metrics.essential if r.satisfied],
        "unsatisfied": [r.requirement_id for r in metrics.essential if not r.satisfied],
    }


class BaselineRunner:
    """Evaluates questions one at a time, in dataset order."""

    def __init__(
        self,
        *,
        dataset: GoldenDataset,
        evidence: EvidenceMap,
        retriever: Retriever,
        generator: MeteredProvider,
        judge: MeteredProvider,
        requests: Mapping[str, RetrievalRequest],
        options: RagOptions,
        log: RunLog,
    ) -> None:
        require_development(dataset)
        self._dataset = dataset
        self._evidence = evidence
        self._retriever = RecordingRetriever(retriever)
        self._service = RagService(self._retriever, generator)
        self._generator = generator
        self._judge_provider = judge
        self._judge = Judge(judge)
        self._requests = requests
        self._options = options
        self._log = log
        self._source = (evidence.collection.document_id, evidence.collection.edition_id)
        self._failures = 0

    def run(self, *, max_questions: int | None = None) -> RunOutcome:
        """Continue until done, ``max_questions`` are finished in total (over
        all sessions), or a limit, an unavailable database or a provider
        refusal stops the run. Calls that an earlier session left uncertain are
        closed first, never repeated."""
        for query in self._dataset.queries:
            self._close_interrupted(query)
        finished = set(self._log.items("finished"))
        for query in self._dataset.queries:
            if query.query_id in finished:
                continue
            if max_questions is not None and len(finished) >= max_questions:
                return self._stop("question_limit")
            try:
                stop = self._question(query)
            except BudgetExceededError as error:
                logger.warning("%s", error)  # says which limit
                return self._stop("budget_exhausted")
            except KeyboardInterrupt:
                self._close_interrupted(query)
                return self._stop("interrupted")
            finished = set(self._log.items("finished"))
            if stop is not None:
                return self._stop(stop)
        return RunOutcome(None)

    def _stop(self, reason: str) -> RunOutcome:
        self._log.append({"type": "stopped", "reason": reason})
        logger.warning("run stopped: %s", reason)
        return RunOutcome(reason)

    def _close_interrupted(self, query: GoldenQuery) -> None:
        """Give an outcome to a question whose call started but has no recorded
        result. The call may have been billed. A rejected call is not one of
        them: its question stays open."""
        qid = query.query_id
        if qid in self._log.items("finished"):
            return
        base = self._log.items("generated").get(qid)
        if base is not None:
            if qid in self._log.uncertain("judge"):
                self._finish(query, base, judge=_judge_failure("interrupted"))
        elif qid in self._log.uncertain("generator"):
            record = self._base(query)
            record["called"]["generator"] = True
            self._finish(query, record, outcome="interrupted")

    # ------------------------------------------------------- one question

    def _question(self, query: GoldenQuery) -> str | None:
        """Finish one question; returns a reason to stop the run, or None."""
        base = self._log.items("generated").get(query.query_id)
        if base is None:
            base, stop = self._generate(query)
            if base is None:
                return stop
        return self._judge_answer(query, base)

    def _generate(self, query: GoldenQuery) -> tuple[dict[str, Any] | None, str | None]:
        """The generated record, or None when the question finished without one
        or the run must stop."""
        self._generator.begin(query.query_id)
        self._retriever.last = None
        cited: CitedRagResult | None = None
        failure: tuple[str, Exception] | None = None
        try:
            result = self._service.answer(self._requests[query.query_id], self._options)
            cited = resolve_citations(result)
        except QUESTION_FAILURES as error:
            failure = ("retrieval_failure", error)
        except RETRIEVAL_UNAVAILABLE as error:
            # Retrieval comes before the generator, so no call was made.
            return None, self._leave_open(
                query, "retrieval", error, "retrieval_unavailable"
            )
        except ProviderError as error:
            if (reason := refusal(error)) is not None:
                return None, self._leave_open(query, "generation", error, reason)
            failure = ("provider_failure", error)
        except PIPELINE_FAILURES as error:
            failure = ("pipeline_failure", error)

        if failure is not None:
            outcome, error = failure
            record = self._base(query)
            self._add_retrieval(query, record, self._retriever.last)
            record["error"] = type(error).__name__
            self._finish(query, record, outcome=outcome)
            if outcome == "provider_failure":
                return None, self._provider_stop(error)
            return None, None

        record = self._completed(query, cited)
        outcome = {
            "insufficient_evidence": "application_insufficient_evidence",
            "context_budget_exhausted": "context_budget_exhausted",
            "incomplete": "incomplete_output",
            "empty_output": "empty_output",
        }.get(cited.rag_status)
        if outcome is not None:
            self._finish(query, record, outcome=outcome)
            return None, None
        self._log.append(
            {"type": "generated", "item": query.query_id, "record": record}
        )
        return record, None

    def _judge_answer(self, query: GoldenQuery, base: dict[str, Any]) -> str | None:
        case = build_case(
            query,
            answer=base["answer"],
            context=base["context"],
            source_ids=base["source_ids"],
        )
        self._judge_provider.begin(query.query_id)
        judged, error = judge_case(self._judge, self._judge_provider, case)
        if (reason := refusal(error)) is not None:
            # The answer is already logged; only its judgment is still missing.
            return self._leave_open(query, "judging", error, reason)
        self._finish(query, base, judge=judged)
        return self._provider_stop(error)

    def _leave_open(
        self, query: GoldenQuery, stage: str, error: Exception, reason: str
    ) -> str:
        self._log.attempt_failed(
            query.query_id, stage=stage, error=type(error).__name__, reason=reason
        )
        return reason

    def _provider_stop(self, error: Exception | None) -> str | None:
        if error is None:
            self._failures = 0
            return None
        self._failures += 1
        if self._failures >= MAX_CONSECUTIVE_PROVIDER_FAILURES:
            return "repeated_provider_failures"
        return None

    # ------------------------------------------------------------ records

    def _base(self, query: GoldenQuery) -> dict[str, Any]:
        """A record with everything unknown."""
        uncovered = self._evidence.unresolved.get(query.query_id)
        return {
            "item": query.query_id,
            "category": query.category,
            "difficulty": query.difficulty,
            "question": query.query,
            "rag_status": None,
            "citation_status": None,
            "finish_reason": None,
            "answer": None,
            "canonical_abstention": None,
            "context": None,
            "source_ids": [],
            "reported_models": {"generator": None, "judge": None},
            "retrieval": None,
            "retained": None,
            "not_coverable": None
            if uncovered is None
            else {"requirements": list(uncovered), "retrieved": [], "retained": []},
            "chunks": None,
            "citations": None,
            "latency_ms": {},
            "usage": {
                "generator": usage_dict(self._generator.last_usage)
                if self._generator.item == query.query_id
                else None,
                "judge": None,
            },
            "called": {
                "generator": self._generator.item == query.query_id
                and self._generator.called,
                "judge": False,
            },
            "error": None,
        }

    def _measure(self, query: GoldenQuery, chunks: Sequence[Any]) -> dict[str, Any]:
        return _evidence(
            evaluate_query(
                query,
                _ranking(chunks),
                k=self._requests[query.query_id].top_k,
                source=self._source,
            )
        )

    def _add_retrieval(
        self,
        query: GoldenQuery,
        record: dict[str, Any],
        response: RetrievalResponse | None,
    ) -> None:
        if response is not None:
            self._add_evidence(query, record, "retrieval", response.results)

    def _add_evidence(
        self,
        query: GoldenQuery,
        record: dict[str, Any],
        stage: str,
        chunks: Sequence[Any],
    ) -> None:
        """As in AFT-015, a question whose evidence the collection cannot cover
        is not scored. What was found for its other requirements is still kept,
        so that an unmet one is charged to the right cause."""
        measured = self._measure(query, chunks)
        if record["not_coverable"] is None:
            record[stage] = measured
        else:
            key = "retrieved" if stage == "retrieval" else "retained"
            record["not_coverable"][key] = measured["satisfied"]

    def _completed(self, query: GoldenQuery, cited: CitedRagResult) -> dict[str, Any]:
        rag: RagResult = cited.rag
        record = self._base(query)
        self._add_retrieval(query, record, rag.retrieval)
        if rag.retrieval is not None:
            self._add_evidence(query, record, "retained", rag.sources)
        t = rag.timings
        record.update(
            rag_status=rag.status,
            citation_status=cited.status,
            finish_reason=rag.finish_reason,
            answer=rag.answer,
            canonical_abstention=rag.status == "generated"
            and is_canonical_abstention(rag.answer),
            context=rag.context.context,
            source_ids=[s.source_id for s in rag.sources],
            reported_models={"generator": rag.model, "judge": None},
            chunks={
                "retrieved": rag.context.input_chunks,
                "included": rag.context.included_chunks,
                "excluded": rag.context.excluded_chunks,
                "duplicates": rag.context.duplicates_removed,
            },
            latency_ms={
                "retrieval": t.retrieval_ms,
                "assembly": t.assembly_ms,
                "prompt": t.prompt_ms,
                "generation": t.generation_ms,
                "citation": cited.citation_ms,
                "application": t.total_ms + cited.citation_ms,
            },
        )
        if rag.status == "generated":
            record["citations"] = {
                "sources_resolved": len(cited.citations),
                "sources_unresolved": len(cited.unresolved),
                "occurrences_resolved": sum(c.occurrences for c in cited.citations),
                "occurrences_unresolved": sum(u.occurrences for u in cited.unresolved),
                "malformed": len(cited.malformed),
                "malformed_reasons": dict(Counter(m.reason for m in cited.malformed)),
            }
        return record

    def _finish(
        self,
        query: GoldenQuery,
        base: Mapping[str, Any],
        *,
        outcome: str | None = None,
        judge: Mapping[str, Any] | None = None,
    ) -> None:
        record = final_record(base, outcome=outcome, judge=judge)
        event = {"type": "finished", "item": query.query_id, "record": record}
        if judge is not None and judge["reply"] is not None:
            event["judge_reply"] = judge["reply"]  # kept for diagnosing failures
        self._log.append(event)
        logger.info("%s: %s", query.query_id, record["outcome"])


def final_record(
    base: Mapping[str, Any],
    *,
    outcome: str | None = None,
    judge: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """``base`` with its outcome, metrics and failure analysis. The only place
    where they are decided, for live runs and offline replays alike."""
    record = {**base, "judge": _no_judge()}
    if judge is not None:
        record["judge"] = {
            k: judge[k] for k in ("counts", "failure", "judgment", "quoted_share")
        }
        record["usage"] = {**base["usage"], "judge": judge["usage"]}
        record["called"] = {**base["called"], "judge": True}
        record["latency_ms"] = {**base["latency_ms"], "judge": judge["latency_ms"]}
        record["reported_models"] = {
            **base["reported_models"],
            "judge": judge["model"],
        }
        judgment = judge["judgment"]
        if judgment is None:
            outcome = "judge_failure"
        else:
            retained = base["retained"]
            outcome = classify_outcome(
                answer_type=judgment["answer_type"],
                context_answerability=judgment["context_answerability"],
                evidence_retained=retained and retained["evidence_complete"],
            )
    record["outcome"] = outcome
    record["metrics"] = item_metrics(record)
    record["strict_success"] = strict_success(record)
    record["failure"] = failure_analysis(record)
    record["human_review"] = "not_reviewed"
    return record


def _no_judge() -> dict[str, Any]:
    return {"counts": None, "failure": None, "judgment": None, "quoted_share": None}


def _judge_failure(code: str) -> dict[str, Any]:
    return {
        **_no_judge(),
        "failure": code,
        "usage": None,
        "latency_ms": None,
        "model": None,
        "reply": None,
    }


def judge_case(
    judge: Judge, provider: MeteredProvider, case: JudgeCase
) -> tuple[dict[str, Any], ProviderError | None]:
    """One judge call as plain JSON. A failure keeps its code and has no
    counts; ``BudgetExceededError`` propagates because no call was made."""
    try:
        result = judge.evaluate(case)
    except ProviderError as error:
        failed = _judge_failure(f"provider:{type(error).__name__}")
        return {**failed, "usage": usage_dict(provider.last_usage)}, error
    judgment = result.judgment
    return {
        "counts": None if judgment is None else judgment_counts(judgment, case),
        "failure": result.failure,
        "judgment": None if judgment is None else judgment_dict(judgment),
        "quoted_share": None if judgment is None else quoted_share(judgment, case),
        "usage": usage_dict(result.usage),
        "latency_ms": result.latency_ms,
        "model": result.model,
        "reply": result.reply,
    }, None
