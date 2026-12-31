"""AFT-040: calibration and the command line. Offline: no database or model."""

from __future__ import annotations

import ast
import json
import pathlib
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from test_evaluation import CHUNKS, collection, dataset
from test_rag_runner import COMPLETE, QUERIES

from backend.database import DatabaseConnectionError
from backend.evaluation import rag_baseline as cli
from backend.evaluation.budget import MODEL_PRICES
from backend.evaluation.judge import JUDGE_MODEL, Judge, Judgment
from backend.evaluation.judge_calibration import (
    CALIBRATION_PATH,
    CalibrationError,
    agreement,
    freeze_labels,
    judge_labels,
    label_template,
    load_calibration,
    load_frozen_labels,
)
from backend.evaluation.metrics import EvaluationInputError
from backend.evaluation.rag_metrics import METRICS_VERSION
from backend.evaluation.rag_simulation import SimulatedJudge
from backend.evaluation.run_log import RunLog
from backend.llm import (
    CLAUDE_MODELS,
    DEFAULT_CLAUDE_MODEL,
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderRequestError,
    ProviderTimeoutError,
)

pytestmark = pytest.mark.unit

NEW_MODULES = (
    "budget",
    "judge",
    "judge_calibration",
    "rag_baseline",
    "rag_metrics",
    "rag_replay",
    "rag_report",
    "rag_runner",
    "rag_simulation",
    "run_log",
)
FINGERPRINT = "a" * 64


@pytest.fixture(autouse=True)
def sealed(monkeypatch: pytest.MonkeyPatch) -> None:
    """No network, no credentials, and no way to open the holdout file."""
    import socket

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for name in ("AFT_TOP_K", "AFT_MAX_CONTEXT_CHARS", "AFT_MAX_OUTPUT_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    original = pathlib.Path.open

    def guarded(self: Path, *args: Any, **kwargs: Any) -> Any:
        assert "holdout" not in str(self), "the holdout was opened"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "open", guarded)


@pytest.fixture(scope="module")
def calibration() -> Any:
    return load_calibration(*cli.development())


def filled(calibration: Any) -> dict[str, Any]:
    """Synthetic labels for testing the mechanics; not a human judgment."""
    data = json.loads(json.dumps(label_template(calibration)))
    for e in data["examples"]:
        e["answer_type"], e["context_answerability"] = "answer", "sufficient"
        for s in e["segments"]:
            s["correctness"], s["grounded"] = "correct", True
        for c in e["citations"]:
            c["supports"] = False
        for r in e["requirements"]:
            r["status"] = "met"
    return data


def freeze(calibration: Any, data: dict[str, Any], by: str = "reviewer-1") -> Any:
    return freeze_labels(json.dumps(data), calibration, labelled_by=by)


# --- holdout ------------------------------------------------------------------------


@pytest.mark.parametrize("module", NEW_MODULES)
def test_no_new_module_can_name_the_holdout_loader(module: str):
    source = Path(cli.__file__).with_name(f"{module}.py").read_text(encoding="utf-8")
    names = {
        getattr(n, "id", None) or getattr(n, "attr", None) or getattr(n, "name", None)
        for n in ast.walk(ast.parse(source))
    }
    assert not {"load_holdout", "HOLDOUT_PATH", "load_split"} & names


def test_there_is_no_split_option(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit):
        cli.main(["run", "--provider", "mock", "--split", "holdout"])
    assert "unrecognized arguments" in capsys.readouterr().err


def test_only_the_frozen_development_file_is_accepted(monkeypatch: pytest.MonkeyPatch):
    data, _ = cli.development()
    assert len(data.queries) == 30
    monkeypatch.setattr(cli, "load_development", lambda: (data, "0" * 64))
    with pytest.raises(EvaluationInputError, match="frozen v1"):
        cli.development()


# --- paid-call arguments ----------------------------------------------------------------

PAID = ["--approve-paid-calls", "--max-cost-usd", "1", "--max-judge-calls", "3"]
RUN = [*PAID, "--max-generator-calls", "3"]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["run"], "--provider"),
        (["run", "--provider", "claude"], "--approve-paid-calls"),
        (["run", "--provider", "claude", *RUN[1:]], "--approve-paid-calls"),
        (["run", "--provider", "claude", *PAID], "--max-generator-calls"),
        (["run", "--provider", "claude", *RUN, "--max-cost-usd", "4.51"], "ceiling"),
        (["run", "--provider", "claude", *RUN, "--max-judge-calls", "31"], "ceiling"),
        (["run", "--provider", "claude", *RUN, "--max-generator-calls", "31"], "ceil"),
        (["run", "--provider", "claude", *RUN, "--max-cost-usd", "nan"], "positive"),
        (["run", "--provider", "claude", *RUN, "--max-cost-usd", "0"], "positive"),
        (["run", "--provider", "mock", "--approve-paid-calls"], "do not apply"),
        (
            [
                "calibrate",
                "--frozen-labels",
                "x",
                "--annotation-source",
                "human",
                "--provider",
                "claude",
                *PAID,
                "--max-judge-calls",
                "13",
            ],
            "ceiling",
        ),
        (["calibrate", "--provider", "mock"], "--frozen-labels"),
        (
            ["calibrate", "--provider", "mock", "--frozen-labels", "x"],
            "--annotation-source",
        ),
    ],
)
def test_arguments_are_refused_before_any_work(
    argv: list[str],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    def no_work(*args: Any) -> None:
        raise AssertionError("work started")

    monkeypatch.setattr(cli, "development", no_work)
    monkeypatch.setattr(cli, "baseline_settings", no_work)
    with pytest.raises(SystemExit) as caught:
        cli.main(argv)
    assert caught.value.code == 2
    assert message in capsys.readouterr().err


def test_claude_mode_without_a_key_fails_and_never_uses_a_mock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setenv("AFT_CHUNK_SET_ID", "47")
    monkeypatch.setenv("AFT_EMBEDDING_FINGERPRINT", FINGERPRINT)
    argv = ["run", "--provider", "claude", *RUN, "--out", str(tmp_path)]
    assert cli.main(argv) == 1
    assert "ProviderConfigurationError" in caplog.text
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("AFT_TOP_K", "7"),
        ("AFT_MAX_CONTEXT_CHARS", "7"),
        ("AFT_MAX_OUTPUT_TOKENS", "7"),
        ("AFT_RETRIEVAL_STRATEGY", "hybrid"),
    ],
)
def test_non_baseline_settings_are_refused(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
):
    monkeypatch.setenv("AFT_CHUNK_SET_ID", "47")
    monkeypatch.setenv("AFT_EMBEDDING_FINGERPRINT", FINGERPRINT)
    cli.baseline_settings()
    monkeypatch.setenv(name, value)
    with pytest.raises(EvaluationInputError, match=name):
        cli.baseline_settings()


def test_the_run_configuration_identifies_everything_that_matters(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("AFT_CHUNK_SET_ID", "47")
    monkeypatch.setenv("AFT_EMBEDDING_FINGERPRINT", FINGERPRINT)
    data, sha = cli.development()
    config = cli.baseline_config(
        kind="claude",
        dataset=data,
        sha256=sha,
        settings=cli.baseline_settings(),
        collection={},
        embedding={},
    )
    assert config["simulated"] is False
    assert config["retrieval"]["top_k"] == 10
    g, j = config["generation"], config["judge"]
    assert (g["model"], g["prompt"]) == ("claude-haiku-5-5", "grounded_answer@1.2.0")
    assert (g["max_context_chars"], g["max_output_tokens"]) == (12_000, 1_024)
    assert g["thinking"] == "disabled" and len(g["prompt_sha256"]) == 64
    assert (j["model"], j["effort"], j["prompt"]) == (
        "claude-sonnet-5-6",
        "medium",
        "rag_judge@1.1.0",
    )
    assert config["dataset"]["split"] == "development"


def test_both_models_are_supported_and_priced():
    assert {DEFAULT_CLAUDE_MODEL, JUDGE_MODEL} == set(MODEL_PRICES)
    assert set(MODEL_PRICES) <= set(CLAUDE_MODELS)
    assert Decimal("4.50") == cli.CEILING.max_usd


# --- calibration data and labels -----------------------------------------------------------


def test_calibration_examples_use_only_development_evidence(calibration: Any):
    assert len(calibration.cases) == 12
    data, _ = cli.development()
    excerpts = {
        s.text
        for q in data.queries
        for r in q.evidence
        for a in r.alternatives
        for s in a.segments
    }
    for case in calibration.cases.values():
        assert any(e in case.context for e in excerpts)


def test_a_calibration_for_another_dataset_is_refused(tmp_path: Path):
    data, sha = cli.development()
    with pytest.raises(CalibrationError, match="another dataset"):
        load_calibration(data, "0" * 64)
    raw = json.loads(CALIBRATION_PATH.read_text())
    raw["examples"][0]["context"][0]["requirement_id"] = "nope"
    bad = tmp_path / "c.json"
    bad.write_text(json.dumps(raw))
    with pytest.raises(CalibrationError, match="cal-01"):
        load_calibration(data, sha, bad)
    bad.write_text("{}")
    with pytest.raises(CalibrationError, match="malformed"):
        load_calibration(data, sha, bad)


def test_the_template_does_not_reveal_what_an_example_tests(calibration: Any):
    text = json.dumps(label_template(calibration))
    assert "designed_to_test" not in text and "contradicted claim" not in text


def test_labels_must_be_complete_and_nothing_else_changed(calibration: Any):
    record = freeze(calibration, filled(calibration))
    assert set(record["labels"]) == set(calibration.cases)

    with pytest.raises(CalibrationError, match="missing or invalid label"):
        freeze(calibration, label_template(calibration))
    data = filled(calibration)
    data["examples"][0]["answer"] = "edited"
    with pytest.raises(CalibrationError, match="other than the labels"):
        freeze(calibration, data)
    data = filled(calibration)
    data["examples"][0]["segments"][0]["grounded"] = None
    with pytest.raises(CalibrationError, match="grounded"):
        freeze(calibration, data)
    data = filled(calibration)
    for e in data["examples"]:
        for c in e["citations"]:
            c["supports"] = True
    with pytest.raises(CalibrationError, match="not supplied"):
        freeze(calibration, data)
    with pytest.raises(CalibrationError, match="reviewer name"):
        freeze(calibration, filled(calibration), by="A Person")


def test_frozen_labels_cannot_be_edited(calibration: Any, tmp_path: Path):
    path = tmp_path / "frozen.json"
    record = freeze(calibration, filled(calibration))
    path.write_text(json.dumps(record))
    assert load_frozen_labels(path, calibration).labelled_by == "reviewer-1"
    record["labels"]["cal-01"]["answer_type"]["answer"] = "partial"
    path.write_text(json.dumps(record))
    with pytest.raises(CalibrationError, match="changed after freezing"):
        load_frozen_labels(path, calibration)
    path.write_text("[]")
    with pytest.raises(CalibrationError):
        load_frozen_labels(path, calibration)


def test_agreement_lists_disagreements_and_their_direction(calibration: Any):
    human = freeze(calibration, filled(calibration))["labels"]
    human["cal-03"]["claim_correctness"]["1"] = "contradicted"
    judged: dict[str, Any] = dict.fromkeys(calibration.cases)
    case = calibration.cases["cal-03"]
    judgment = Judge(SimulatedJudge()).evaluate(case).judgment
    assert isinstance(judgment, Judgment)
    judged["cal-03"] = judge_labels(judgment, case)
    result = agreement(human, judged)
    assert (result["examples"], result["examples_judged"]) == (12, 1)
    assert "cal-01" in result["examples_without_judgment"]
    correctness = result["categories"]["claim_correctness"]
    assert (correctness["agreed"], correctness["compared"]) == (0, 1)
    assert correctness["judge_more_favourable"] == 1
    assert correctness["disagreements"] == [
        {
            "example_id": "cal-03",
            "label": "1",
            "annotation": "contradicted",
            "judge": "correct",
        }
    ]
    empty = agreement(human, dict.fromkeys(calibration.cases))
    assert empty["categories"]["groundedness"]["agreement"] is None


# --- calibration commands -------------------------------------------------------------------


@pytest.fixture
def frozen(calibration: Any, tmp_path: Path) -> Path:
    template, labels = tmp_path / "labels.json", tmp_path / "filled.json"
    assert cli.main(["labels", "--out", str(template)]) == 0
    assert json.loads(template.read_text()) == label_template(calibration)
    labels.write_text(json.dumps(filled(calibration)))
    out = tmp_path / "frozen.json"
    argv = ["freeze", "--labels", str(labels), "--labelled-by", "test", "--out"]
    assert cli.main([*argv, str(out)]) == 0
    assert cli.main([*argv, str(out)]) == 1  # never overwritten
    return out


def calibrate(frozen: Path, out: Path, *extra: str) -> int:
    argv = ["calibrate", "--provider", "mock", "--frozen-labels", str(frozen)]
    if "--annotation-source" not in extra:
        argv += ["--annotation-source", "human"]
    return cli.main([*argv, "--out", str(out), *extra])


def test_calibrate_with_the_simulated_judge(frozen: Path, tmp_path: Path):
    out = tmp_path / "out"
    assert calibrate(frozen, out) == 0
    (report,) = out.glob("*-report-1.json")
    data = json.loads(report.read_text())
    assert data["run"]["complete"] and data["run"]["simulated"]
    assert data["configuration"]["metrics_version"] == METRICS_VERSION
    # The simulated judge labels everything as a claim. Validation refuses that
    # for the two answers that are exactly the prescribed abstention sentence.
    assert data["judge_failures"] == dict.fromkeys(
        ("cal-10", "cal-11"), "abstention_sentence_mislabelled"
    )
    assert data["agreement"]["examples_judged"] == 10
    assert data["costs"]["calls"] == {"generator": 0, "judge": 12}
    (log,) = out.glob("*.jsonl")
    assert calibrate(frozen, out, "--resume", str(log)) == 0  # nothing left to call
    again = json.loads(next(out.glob("*-report-2.json")).read_text())
    assert again["costs"]["calls"]["judge"] == 12


def test_reports_never_present_ai_assisted_annotations_as_human(
    frozen: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    out = tmp_path / "out"
    ai = ("--annotation-source", "ai-assisted")
    assert calibrate(frozen, out, *ai) == 0
    text = next(out.glob("*-report-1.md")).read_text()
    assert "**Annotations: ai-assisted**" in text
    assert "NOT independent human ground truth" in text
    assert "| Annotation | Judge |" in text and "| Human |" not in text
    data = json.loads(next(out.glob("*-report-1.json")).read_text())
    assert data["configuration"]["annotations"]["source"] == "ai-assisted"
    (log,) = out.glob("*.jsonl")
    assert calibrate(frozen, out, "--resume", str(log)) == 1  # now "human"
    assert "annotations" in caplog.text


@pytest.mark.parametrize("changed", ["metrics", "rubric"])
def test_a_calibration_cannot_continue_under_other_rules(
    frozen: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    changed: str,
):
    out = tmp_path / "out"
    with monkeypatch.context() as old:
        if changed == "metrics":
            old.setattr(cli, "METRICS_VERSION", "1.0.0")
        else:
            old.setattr("backend.evaluation.judge.RUBRIC_VERSION", "1.0.0")
        assert calibrate(frozen, out) == 0
    (log,) = out.glob("*.jsonl")
    assert calibrate(frozen, out, "--resume", str(log)) == 1
    assert "the configuration changed" in caplog.text


def test_calibration_resume_needs_the_same_labels(
    frozen: Path, tmp_path: Path, calibration: Any, caplog: pytest.LogCaptureFixture
):
    out = tmp_path / "out"
    calibrate(frozen, out)
    (log,) = out.glob("*.jsonl")
    data = filled(calibration)
    data["examples"][0]["answer_type"] = "partial"
    other = tmp_path / "other.json"
    other.write_text(json.dumps(freeze(calibration, data)))
    assert calibrate(other, out, "--resume", str(log)) == 1
    assert "annotations" in caplog.text


@pytest.mark.parametrize(
    ("error", "reason", "finished"),
    [
        (KeyboardInterrupt(), "interrupted", 1),
        (ProviderTimeoutError("RAW", provider="x"), "repeated_provider_failures", 3),
    ],
)
def test_calibration_stops_and_keeps_a_partial_report(
    frozen: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
    reason: str,
    finished: int,
):
    class Failing:
        def generate(self, request: Any) -> Any:
            raise error

    monkeypatch.setattr(cli, "SimulatedJudge", Failing)
    out = tmp_path / "out"
    assert calibrate(frozen, out) == 3
    data = json.loads(next(out.glob("*-report-1.json")).read_text())
    assert data["run"]["stops"] == [reason]
    assert len(data["judge_failures"]) == finished
    assert len(data["run"]["not_attempted"]) == 12 - finished


def test_calibration_budget_exhaustion(
    frozen: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(cli, "_limits", lambda *a, **k: cli.Limits(Decimal(0), 0, 2))
    out = tmp_path / "out"
    assert calibrate(frozen, out) == 3
    data = json.loads(next(out.glob("*-report-1.json")).read_text())
    assert data["run"]["stops"] == ["budget_exhausted"]
    assert data["agreement"]["examples_judged"] == 2
    assert data["judge_failures"] == {}


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (ProviderAuthenticationError("RAW", provider="x"), "provider_misconfigured"),
        (ProviderConfigurationError("RAW", provider="x"), "provider_misconfigured"),
        (ProviderRequestError("RAW", provider="x"), "provider_refused"),
    ],
)
def test_a_refused_calibration_call_can_be_sent_again(
    frozen: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    reason: str,
):
    class RefusedThird(SimulatedJudge):
        calls = 0

        def generate(self, request: Any) -> Any:
            type(self).calls += 1
            if self.calls == 3:
                raise error
            return super().generate(request)

    monkeypatch.setattr(cli, "SimulatedJudge", RefusedThird)
    monkeypatch.setattr(cli, "_limits", lambda *a, **k: cli.Limits(Decimal(0), 0, 13))
    out = tmp_path / "out"
    assert calibrate(frozen, out) == 3
    (log,) = out.glob("*.jsonl")
    data = json.loads(next(out.glob("*-report-1.json")).read_text())
    assert data["run"]["stops"] == [reason] and data["judge_failures"] == {}
    assert len(data["examples"]) == 2
    assert calibrate(frozen, out, "--resume", str(log)) == 0
    data = json.loads(next(out.glob("*-report-2.json")).read_text())
    assert data["run"]["complete"] and len(data["examples"]) == 12
    assert data["costs"]["calls"]["judge"] == 13  # RefusedThird.calls agrees
    assert data["costs"]["rejected_calls"]["judge"] == 1
    assert RefusedThird.calls == 13
    assert data["run"]["failed_attempts"][0]["finished_later"]
    assert "RAW" not in log.read_text()


# --- recovery through the run command ---------------------------------------------------------


def test_a_database_outage_ends_with_exit_code_3_and_can_be_resumed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from contextlib import nullcontext
    from types import SimpleNamespace

    class Retriever:
        down = True
        calls = 0

        def __init__(self, service: Any) -> None:
            pass

        def search(self, request: Any) -> Any:
            type(self).calls += 1
            if self.down and self.calls == 4:  # one warm-up, then q-1 to q-3
                raise DatabaseConnectionError("the database is unreachable")
            return COMPLETE

    monkeypatch.setenv("AFT_CHUNK_SET_ID", "47")
    monkeypatch.setenv("AFT_EMBEDDING_FINGERPRINT", FINGERPRINT)
    monkeypatch.setattr(cli, "SemanticRetriever", Retriever)
    monkeypatch.setattr(cli, "development", lambda: (dataset(*QUERIES), "5" * 64))
    monkeypatch.setattr(cli, "connect", lambda: nullcontext(SimpleNamespace()))
    monkeypatch.setattr(
        cli, "resolve_collection", lambda *a, **k: collection(chunk_set_id=47)
    )
    monkeypatch.setattr(cli, "load_chunks", lambda *a: list(CHUNKS.values()))
    space = {"model_id": "m", "revision": "r", "dimensions": 1, "seq_len": 1}
    service = SimpleNamespace(fingerprint=FINGERPRINT, space=SimpleNamespace(**space))

    def run(*extra: str) -> int:
        argv = ["run", "--provider", "mock", "--out", str(tmp_path), *extra]
        args = cli._parser().parse_args(argv)
        return cli.run_baseline(args, load_embeddings=lambda: service)

    assert run() == 3
    (log,) = tmp_path.glob("*.jsonl")
    assert list(RunLog.load(log).items("finished")) == ["q-1", "q-2"]
    Retriever.down = False
    assert run("--resume", str(log)) == 0
    data = json.loads(next(tmp_path.glob("*-report-2.json")).read_text())
    assert data["run"]["complete"]
    assert data["costs"]["calls"] == {"generator": 5, "judge": 5}
    assert data["run"]["stops"] == ["retrieval_unavailable"]


def test_a_higher_call_limit_must_be_given_and_is_bounded_by_the_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    path = tmp_path / "run.jsonl"
    log = RunLog.create(path, kind="baseline", config={})
    call = {"item": "q-1", "role": "judge"}
    log.append({"type": "call_started", **call, "reserved_usd": "0.1"})
    log.append(
        {
            "type": "call_finished",
            **call,
            "status": "rejected",
            "charged_usd": "0",
            "basis": "released",
        }
    )
    monkeypatch.setattr(cli, "run_baseline", lambda args: args.max_judge_calls)
    argv = ["run", "--provider", "claude", *RUN, "--resume", str(path)]
    assert cli.main([*argv, "--max-judge-calls", "31"]) == 31
    for more in (
        ["--max-judge-calls", "32"],
        ["--max-generator-calls", "31"],
        ["--max-cost-usd", "4.51"],
    ):
        with pytest.raises(SystemExit) as caught:
            cli.main([*argv, *more])
        assert caught.value.code == 2
        assert "ceiling" in capsys.readouterr().err
    assert cli.main([*argv[:-1], str(tmp_path / "none.jsonl")]) == 1
