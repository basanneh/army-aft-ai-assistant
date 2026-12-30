"""AFT-040: the baseline runner, its reports, stops and resuming. Offline.

The real RagService, citation resolver, judge validation, ledger and log run
over a fake retriever and mock providers on the synthetic AFT-015 document.
"""

from __future__ import annotations

import json
import logging
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from test_evaluation import CHUNKS, EDITION, Q1, collection, dataset, query
from test_rag_service import FP, FakeRetriever, chunk, response

from backend.evaluation.budget import FREE, Limits, MeteredProvider, ModelPrice
from backend.evaluation.mapping import map_evidence
from backend.evaluation.metrics import EvaluationInputError
from backend.evaluation.rag_report import (
    build_baseline_report,
    render_baseline,
    write_report,
)
from backend.evaluation.rag_runner import BaselineRunner, RunOutcome
from backend.evaluation.rag_simulation import SimulatedJudge
from backend.evaluation.run_log import RunLog
from backend.ingestion.chunking import ChunkSpan
from backend.llm import (
    GenerationRequest,
    MockProvider,
    ProviderAuthenticationError,
    ProviderTimeoutError,
    TokenUsage,
)
from backend.rag import RagOptions
from backend.retrieval import RetrievalDatabaseError, RetrievalRequest

pytestmark = pytest.mark.unit

ANSWER = "ANSWER-SENTINEL is stated here [Source 1]."
EVIDENCE = "EVIDENCE-SENTINEL"
PRICE = ModelPrice(Decimal("2"), Decimal("10"))
QUERIES = tuple(query(f"q-{n}", Q1["evidence"]) for n in (1, 2, 3, 4, 5))


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def source(n: int, page: int, start: int, end: int) -> Any:
    return chunk(
        n,
        document_id="drill-doc",
        edition_id=EDITION,
        text=f"{EVIDENCE} {n}",
        pages=(page,),
        page_labels=(),
        source_spans=(ChunkSpan(page, start, end),),
    )


COMPLETE = response(
    source(1, 1, 0, 38),
    source(2, 2, 0, 16),
    edition_id=EDITION,
    document_id="drill-doc",
)


class Sequence:
    """Answers each call with the next step; the last one repeats."""

    def __init__(self, *steps: Any) -> None:
        self.steps, self.calls = list(steps), 0
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> Any:
        step = self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        self.requests.append(request)
        if isinstance(step, BaseException):
            raise step
        return step.generate(request)


class Harness:
    def __init__(
        self,
        path: Path,
        *,
        generator: Any = None,
        judge: Any = None,
        retrieved: Any = COMPLETE,
        queries: tuple[dict[str, Any], ...] = QUERIES,
        limits: Limits | None = None,
        price: ModelPrice = FREE,
        max_context_chars: int = 8_000,
        log: RunLog | None = None,
    ) -> None:
        self.data = dataset(*queries)
        self.generator = Sequence(generator or MockProvider(text=ANSWER))
        self.judge = Sequence(judge or SimulatedJudge())
        if isinstance(generator, Sequence):
            self.generator = generator
        if isinstance(judge, Sequence):
            self.judge = judge
        ids = [q.query_id for q in self.data.queries]
        config = {"simulated": True, "dataset": {"query_ids": ids}}
        self.log = log or RunLog.create(path, kind="baseline", config=config)
        self.ledger = self.log.ledger(limits or Limits(Decimal(5), 30, 30))
        self.retriever = FakeRetriever(retrieved)

        def meter(inner: Any, role: str) -> MeteredProvider:
            return MeteredProvider(
                inner,
                role=role,
                price=price,
                ledger=self.ledger,
                record=self.log.append,
            )

        self.runner = BaselineRunner(
            dataset=self.data,
            evidence=map_evidence(self.data, collection(), list(CHUNKS.values())),
            retriever=self.retriever,
            generator=meter(self.generator, "generator"),
            judge=meter(self.judge, "judge"),
            requests={i: RetrievalRequest(f"question {i}?", 47, FP) for i in ids},
            options=RagOptions(max_context_chars, 256),
            log=self.log,
        )

    def records(self) -> dict[str, dict[str, Any]]:
        return self.log.items("finished")

    def report(self) -> dict[str, Any]:
        return build_baseline_report(self.log, self.ledger)


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "run.jsonl"


def err(kind: type[Exception]) -> Exception:
    return kind("RAW-SENTINEL", provider="mock")


# --- complete runs -----------------------------------------------------------------


def test_complete_run(path: Path):
    h = Harness(path)
    assert h.runner.run() == RunOutcome(None)
    assert (h.generator.calls, h.judge.calls) == (5, 5)
    r = h.records()["q-1"]
    assert r["outcome"] == "answered" and r["strict_success"] is True
    assert r["retrieval"]["evidence_complete"] and r["retained"]["evidence_complete"]
    assert r["chunks"] == {
        "retrieved": 2,
        "included": 2,
        "excluded": 0,
        "duplicates": 0,
    }
    assert r["latency_ms"]["application"] >= r["latency_ms"]["retrieval"]
    assert r["human_review"] == "not_reviewed"
    report = h.report()
    assert report["run"]["complete"]
    assert report["aggregate"]["system"]["strict_success"]["successes"] == 5
    assert "context" not in report["questions"][0]
    text = render_baseline(report)
    assert "Simulated providers" in text and "Partial report" not in text


def test_generator_never_sees_references_and_judge_sees_the_supplied_context(
    path: Path,
):
    h = Harness(path, queries=QUERIES[:1])
    h.runner.run()
    sent = h.generator.requests[0].model_dump_json()
    assert "requirement" not in sent and "bravo charlie delta" not in sent
    judge = h.judge.requests[0].messages[0].content
    context = h.log.items("generated")["q-1"]["context"]
    assert "bravo charlie delta" in judge and f"{EVIDENCE} 2" in judge
    assert (
        context
        in json.loads(
            __import__("html").unescape(judge[judge.index("{") : judge.rindex("\n</")])
        ).values()
    )


def test_context_budget_loss_is_measured_between_the_stages(path: Path):
    size = len(
        Harness(path.with_name("probe"), queries=QUERIES[:1])
        .runner._service.answer(RetrievalRequest("q?", 47, FP), RagOptions(8_000, 256))
        .context.context
    )
    h = Harness(path, queries=QUERIES[:1], max_context_chars=size - 1)
    h.runner.run()
    r = h.records()["q-1"]
    assert r["chunks"]["excluded"] == 1
    assert r["retrieval"]["satisfied"] == ["r1", "r2"]
    assert r["retained"]["satisfied"] == ["r1"]


# --- outcomes that never reach the judge ----------------------------------------------


@pytest.mark.parametrize(
    ("options", "outcome", "calls"),
    [
        (
            {
                "retrieved": response(edition_id=EDITION, document_id="drill-doc"),
            },
            "application_insufficient_evidence",
            0,
        ),
        ({"max_context_chars": 10}, "context_budget_exhausted", 0),
        (
            {"generator": MockProvider(text="cut", finish_reason="length")},
            "incomplete_output",
            1,
        ),
        ({"generator": MockProvider(text="")}, "empty_output", 1),
        ({"retrieved": RetrievalDatabaseError("RAW-SENTINEL")}, "retrieval_failure", 0),
        (
            {"generator": MockProvider(error=err(ProviderTimeoutError))},
            "provider_failure",
            1,
        ),
        (
            {"retrieved": response(source(1, 1, 0, 38))},  # another edition's metadata
            "pipeline_failure",
            0,
        ),
    ],
)
def test_unjudged_outcomes_are_recorded(
    path: Path, options: dict[str, Any], outcome: str, calls: int
):
    h = Harness(path, queries=QUERIES[:1], **options)
    h.runner.run()
    r = h.records()["q-1"]
    assert r["outcome"] == outcome
    assert (h.generator.calls, h.judge.calls) == (calls, 0)
    assert r["called"] == {"generator": bool(calls), "judge": False}
    assert r["strict_success"] is False
    assert r["metrics"]["correctness_all_claims"] is None
    assert "RAW-SENTINEL" not in path.read_text()
    assert h.report()["aggregate"]["counts"]["attempted"] == 1


def test_a_failed_generation_still_has_its_retrieval_measured(path: Path):
    h = Harness(
        path,
        queries=QUERIES[:1],
        generator=MockProvider(error=err(ProviderTimeoutError)),
    )
    h.runner.run()
    r = h.records()["q-1"]
    assert r["retrieval"]["evidence_complete"] is True
    assert r["error"] == "ProviderTimeoutError"
    assert r["usage"]["generator"] is None  # unknown, not zero


# --- judge failures ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("judge", "failure"),
    [
        (MockProvider(text="no json", output_schema=True), "invalid_json"),
        (
            MockProvider(text="{", finish_reason="length", output_schema=True),
            "stopped_early:length",
        ),
        (
            MockProvider(error=err(ProviderTimeoutError), output_schema=True),
            "provider:ProviderTimeoutError",
        ),
    ],
)
def test_judge_failures_are_evaluation_errors(path: Path, judge: Any, failure: str):
    h = Harness(path, queries=QUERIES[:1], judge=judge)
    h.runner.run()
    r = h.records()["q-1"]
    assert r["outcome"] == "judge_failure" and r["judge"]["failure"] == failure
    assert r["strict_success"] is None and r["answer"] == ANSWER
    assert h.judge.calls == 1
    agg = h.report()["aggregate"]
    assert (agg["counts"]["generated"], agg["counts"]["judged"]) == (1, 0)


# --- stopping and resuming -----------------------------------------------------------------


def test_pilot_questions_are_not_repeated_when_the_run_continues(path: Path):
    h = Harness(path)
    assert h.runner.run(max_questions=3) == RunOutcome("question_limit")
    partial = h.report()
    assert not partial["run"]["complete"]
    assert partial["run"]["not_attempted"] == ["q-4", "q-5"]
    assert "Partial report" in render_baseline(partial)
    again = Harness(path, log=RunLog.load(path))
    assert again.runner.run() == RunOutcome(None)
    assert (again.generator.calls, again.judge.calls) == (2, 2)
    assert again.ledger.calls == {"generator": 5, "judge": 5}
    assert list(again.records()) == ["q-1", "q-2", "q-3", "q-4", "q-5"]


def test_judge_budget_exhaustion_keeps_the_answer_for_a_later_session(path: Path):
    h = Harness(path, limits=Limits(Decimal(5), 30, 1))
    assert h.runner.run() == RunOutcome("budget_exhausted")
    assert (h.generator.calls, h.judge.calls) == (2, 1)
    report = h.report()
    assert report["run"]["awaiting_judgment"] == ["q-2"]
    assert report["aggregate"]["counts"]["attempted"] == 1
    again = Harness(path, log=RunLog.load(path))
    again.runner.run()
    assert (again.generator.calls, again.judge.calls) == (3, 4)  # q-2 judged only
    assert again.report()["run"]["complete"]


def test_cost_exhaustion_stops_before_the_call(path: Path):
    usage = TokenUsage(input_tokens=1000, output_tokens=100)
    h = Harness(
        path,
        generator=MockProvider(text=ANSWER, usage=usage),
        price=PRICE,
        limits=Limits(Decimal("0.0001"), 30, 30),
    )
    assert h.runner.run() == RunOutcome("budget_exhausted")
    assert h.generator.calls == 0 and h.records() == {}
    assert h.report()["aggregate"]["counts"]["not_attempted"] == 5


@pytest.mark.parametrize("role", ["generator", "judge"])
def test_an_interrupted_call_is_recorded_and_never_repeated(path: Path, role: str):
    good = MockProvider(text=ANSWER) if role == "generator" else SimulatedJudge()
    h = Harness(path, **{role: Sequence(good, KeyboardInterrupt())})
    assert h.runner.run() == RunOutcome("interrupted")
    r = h.records()["q-2"]
    assert r["outcome"] == ("interrupted" if role == "generator" else "judge_failure")
    assert r["called"][role] and r["usage"][role] is None
    again = Harness(path, log=RunLog.load(path))
    again.runner.run()
    assert again.generator.calls == 3
    assert again.report()["run"]["complete"]


@pytest.mark.parametrize("role", ["generator", "judge"])
def test_a_killed_process_leaves_uncertain_calls_that_are_not_repeated(
    path: Path, role: str
):
    h = Harness(path, queries=QUERIES[:1])
    h.runner.run()
    lines = path.read_text().splitlines(keepends=True)
    events = [json.loads(x) for x in lines]
    cut = next(
        n
        for n, e in enumerate(events)
        if e["type"] == "call_started" and e["role"] == role
    )
    path.write_text("".join(lines[: cut + 1]))
    again = Harness(path, queries=QUERIES[:1], log=RunLog.load(path))
    assert again.runner.run() == RunOutcome(None)
    assert (again.generator.calls, again.judge.calls) == (0, 0)
    assert again.records()["q-1"]["outcome"] in ("interrupted", "judge_failure")
    assert again.ledger.calls[role] == 1


def test_a_systemic_provider_error_stops_the_run(path: Path):
    h = Harness(path, generator=MockProvider(error=err(ProviderAuthenticationError)))
    assert h.runner.run() == RunOutcome("provider_misconfigured")
    assert h.generator.calls == 1


def test_three_consecutive_provider_failures_stop_the_run(path: Path):
    bad = MockProvider(error=err(ProviderTimeoutError))
    good = MockProvider(text=ANSWER)
    h = Harness(path, generator=Sequence(bad, good, bad, bad, bad))
    assert h.runner.run() == RunOutcome("repeated_provider_failures")
    assert h.generator.calls == 5
    assert h.judge.calls == 1


def test_a_completely_failed_run_still_has_a_readable_report(
    path: Path, tmp_path: Path
):
    h = Harness(path, retrieved=RetrievalDatabaseError("RAW-SENTINEL"))
    assert h.runner.run() == RunOutcome(None)
    report = h.report()
    agg = report["aggregate"]
    assert agg["counts"]["technical_failures"] == 5
    assert agg["quality_when_scored"]["groundedness"]["macro"] is None
    assert agg["system"]["strict_success"]["upper_bound"] == 0.0
    text = render_baseline(report)
    assert "n/a" in text and "RAW-SENTINEL" not in text
    first = write_report(tmp_path / "out", "run", report, text)
    second = write_report(tmp_path / "out", "run", report, text)
    assert (first, second) == ("run-report-1", "run-report-2")
    stored = json.loads((tmp_path / "out" / "run-report-1.json").read_text())
    assert stored == json.loads(json.dumps(report))


def test_limits_cover_the_whole_run_across_sessions(path: Path):
    usage = TokenUsage(input_tokens=1000, output_tokens=100)
    paid = {"generator": MockProvider(text=ANSWER, usage=usage), "price": PRICE}
    h = Harness(path, **paid, limits=Limits(Decimal(5), 3, 3))
    assert h.runner.run(max_questions=3) == RunOutcome("question_limit")
    spent = h.ledger.committed
    assert spent > 0

    same = Harness(path, **paid, log=RunLog.load(path), limits=Limits(Decimal(5), 3, 3))
    assert same.ledger.committed == spent
    assert same.runner.run() == RunOutcome("budget_exhausted")
    assert (same.generator.calls, same.judge.calls) == (0, 0)

    low = Harness(path, **paid, log=RunLog.load(path), limits=Limits(spent, 30, 30))
    assert low.runner.run() == RunOutcome("budget_exhausted")
    assert low.generator.calls == 0


# --- holdout and logs ---------------------------------------------------------------------


def test_the_runner_refuses_other_splits(path: Path):
    h = Harness(path)
    h.data = dataset(*QUERIES, split="holdout")
    with pytest.raises(EvaluationInputError, match="development questions only"):
        BaselineRunner(
            dataset=h.data,
            evidence=None,
            retriever=h.retriever,
            generator=None,
            judge=None,
            requests={},
            options=RagOptions(8_000, 256),
            log=h.log,
        )


def test_logs_hold_no_questions_answers_evidence_or_errors(
    path: Path, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.DEBUG)
    bad = MockProvider(error=err(ProviderTimeoutError))
    h = Harness(path, generator=Sequence(MockProvider(text=ANSWER), bad))
    h.runner.run()
    logged = caplog.text + "".join(str(vars(r)) for r in caplog.records)
    assert "q-1: answered" in logged
    for secret in ("ANSWER-SENTINEL", EVIDENCE, "question q-1", "RAW-SENTINEL"):
        assert secret not in logged
