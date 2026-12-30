"""AFT-040: offline replay of a finished run's saved judge replies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_evaluation import dataset
from test_rag_runner import ANSWER, QUERIES, Harness, Sequence, err

from backend.evaluation import judge, rag_replay
from backend.evaluation import rag_baseline as cli
from backend.evaluation.judge import judge_identity
from backend.evaluation.rag_metrics import METRICS_VERSION
from backend.evaluation.rag_replay import render_replay, replay
from backend.evaluation.rag_report import build_baseline_report
from backend.evaluation.rag_simulation import SimulatedJudge
from backend.evaluation.run_log import RunLog, RunLogError
from backend.llm import MockProvider, ProviderTimeoutError

pytestmark = pytest.mark.unit

SHA = "5" * 64
GAP_ANSWER = f"{ANSWER}\nThe evidence does not say more."


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


class GapJudge(SimulatedJudge):
    """Labels the closing remark as a gap but the answer as an answer."""

    def generate(self, request: Any) -> Any:
        response = super().generate(request)
        data = json.loads(response.text)
        data["segments"][-1].update(kind="coverage_gap", claims=[])
        return response.model_copy(update={"text": json.dumps(data)})


def old_rule(judgment: Any, case: Any) -> None:
    """The metrics 1.1.0 rule: facts beside a gap had to be ``partial``."""
    kinds = {s.kind for s in judgment.segments}
    if {"claims", "coverage_gap"} <= kinds and judgment.answer_type != "partial":
        raise judge.JudgeOutputError("answer_type_contradicts_segments")


def finished_run(path: Path, **options: Any) -> Harness:
    ids = [q["query_id"] for q in QUERIES]
    config = {
        "simulated": True,
        "metrics_version": "1.1.0",
        "dataset": {"query_ids": ids, "sha256": SHA},
        "judge": judge_identity(),
    }
    log = RunLog.create(path, kind="baseline", config=config)
    h = Harness(path, log=log, **options)
    log.append({"type": "session", "limits": h.ledger.limits.as_dict()})
    h.runner.run()
    return h


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "run.jsonl"


def test_a_corrected_rule_recovers_saved_judgments(
    path: Path, monkeypatch: pytest.MonkeyPatch
):
    with monkeypatch.context() as before:
        before.setattr(judge, "_check_consistency", old_rule)
        h = finished_run(
            path, generator=MockProvider(text=GAP_ANSWER), judge=GapJudge()
        )
    calls = (h.generator.calls, h.judge.calls)
    raw = path.read_bytes()
    report = replay(path, dataset(*QUERIES), SHA)

    assert path.read_bytes() == raw  # the log is only read
    assert (h.generator.calls, h.judge.calls) == calls
    c = report["comparison"]
    assert c["original"]["outcomes"]["judge_failure"] == 5
    assert c["original"]["strict_success"]["undetermined"] == 5
    assert c["corrected"]["outcomes"]["answered"] == 5
    assert c["corrected"]["strict_success"]["successes"] == 5
    assert c["original"]["metrics"]["groundedness"]["denominator"] == 0
    assert c["corrected"]["metrics"]["groundedness"]["denominator"] == 5
    assert c["changed_questions"][0] == {
        "item": "q-1",
        "outcome": ["judge_failure", "answered"],
        "strict_success": [None, True],
        "judge_failure": ["answer_type_contradicts_segments", None],
    }
    assert report["replay"]["original_metrics_version"] == "1.1.0"
    assert report["configuration"]["metrics_version"] == METRICS_VERSION
    assert report["costs"]["calls"] == {"generator": 5, "judge": 5}
    text = render_replay(report)
    assert "Offline replay, not a new run" in text
    assert "The original report stays the recorded evaluation" in text


def test_unchanged_rules_reproduce_every_record(path: Path):
    steps = (
        MockProvider(text=ANSWER),
        MockProvider(error=err(ProviderTimeoutError)),
        MockProvider(text="cut", finish_reason="length"),
        MockProvider(text=ANSWER),
    )
    h = finished_run(path, generator=Sequence(*steps))
    report = replay(path, dataset(*QUERIES), SHA)
    assert report["comparison"]["changed_questions"] == []
    assert report["aggregate"] == build_baseline_report(h.log, h.ledger)["aggregate"]


@pytest.mark.parametrize(
    "provider",
    [
        MockProvider(text="{", finish_reason="length", output_schema=True),
        MockProvider(error=err(ProviderTimeoutError), output_schema=True),
        MockProvider(text="not json", output_schema=True),
    ],
)
def test_real_judge_failures_stay_failures(path: Path, provider: MockProvider):
    finished_run(path, judge=Sequence(provider, SimulatedJudge()))
    report = replay(path, dataset(*QUERIES), SHA)
    assert report["comparison"]["changed_questions"] == []
    assert report["questions"][0]["outcome"] == "judge_failure"


def test_unsuitable_logs_are_refused(path: Path, monkeypatch: pytest.MonkeyPatch):
    finished_run(path)
    data = dataset(*QUERIES)
    with pytest.raises(RunLogError, match="another dataset"):
        replay(path, data, "0" * 64)
    with monkeypatch.context() as other:
        other.setattr(rag_replay, "judge_identity", lambda: {"rubric_version": "9"})
        with pytest.raises(RunLogError, match="another rubric"):
            replay(path, data, SHA)
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(lines[:-1]))
    with pytest.raises(RunLogError, match="not finished"):
        replay(path, data, SHA)
    cut = b"".join(lines)[:-5]
    path.write_bytes(cut)
    with pytest.raises(RunLogError, match="cut off"):
        replay(path, data, SHA)
    assert path.read_bytes() == cut


def test_the_command_writes_a_separate_report(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    finished_run(path)
    monkeypatch.setattr(cli, "development", lambda: (dataset(*QUERIES), SHA))
    out = tmp_path / "out"
    assert cli.main(["replay", "--log", str(path), "--out", str(out)]) == 0
    name = f"run-replay-metrics-{METRICS_VERSION}-report-1"
    assert {p.name for p in out.iterdir()} == {f"{name}.json", f"{name}.md"}
    data = json.loads((out / f"{name}.json").read_text())
    assert data["replay"]["new_judge_calls"] == 0
