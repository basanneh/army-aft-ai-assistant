"""AFT-040: cost reservations, call limits and the resumable log. Offline."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from backend.evaluation.budget import (
    MODEL_PRICES,
    BudgetExceededError,
    Ledger,
    Limits,
    MeteredProvider,
    ModelPrice,
    input_token_bound,
    refusal,
    worst_case,
)
from backend.evaluation.run_log import LOG_FORMAT, RunLog, RunLogError, config_sha256
from backend.llm import (
    ChatMessage,
    GenerationRequest,
    MockProvider,
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    TokenUsage,
)

pytestmark = pytest.mark.unit

PRICE = ModelPrice(Decimal("2"), Decimal("10"))
REQUEST = GenerationRequest(
    messages=(ChatMessage(role="user", content="é" * 10),),
    system_prompt="abc",
    max_tokens=1_000,
    output_schema='{"type": "object"}',
)
WORST = worst_case(REQUEST, PRICE)


def limits(usd: Any = 1, generator: int = 5, judge: int = 5) -> Limits:
    return Limits(Decimal(usd), generator, judge)


def metered(inner: Any, ledger: Ledger, events: list[Any]) -> MeteredProvider:
    provider = MeteredProvider(
        inner, role="judge", price=PRICE, ledger=ledger, record=events.append
    )
    provider.begin("q-1")
    return provider


def test_worst_case_counts_bytes_schema_allowance_and_all_output():
    assert input_token_bound(REQUEST) == 20 + 3 + 18 + 2_000
    expected = (Decimal(2041) * 2 * Decimal("1.25") + 1_000 * 10) / 1_000_000
    assert expected == WORST


def test_a_prompt_beyond_its_price_tier_is_refused():
    big = GenerationRequest(messages=(ChatMessage(role="user", content="a" * 99_000),))
    with pytest.raises(BudgetExceededError):
        worst_case(big, MODEL_PRICES["claude-haiku-5-5"])


def test_reported_tokens_replace_the_reservation():
    ledger, events = Ledger(limits()), []
    usage = TokenUsage(input_tokens=100, output_tokens=10)
    metered(MockProvider(usage=usage, output_schema=True), ledger, events).generate(
        REQUEST
    )
    assert ledger.committed == Decimal("0.0003") < WORST
    assert [e["type"] for e in events] == ["call_started", "call_finished"]
    assert events[1]["basis"] == "reported"


@pytest.mark.parametrize(
    "inner",
    [
        MockProvider(usage=None, output_schema=True),
        MockProvider(
            error=ProviderTimeoutError("t", provider="mock"), output_schema=True
        ),
    ],
)
def test_unknown_usage_keeps_the_whole_reservation(inner: MockProvider):
    ledger, events = Ledger(limits()), []
    provider = metered(inner, ledger, events)
    try:
        provider.generate(REQUEST)
    except ProviderTimeoutError:
        assert events[1]["status"] == "error"
    assert ledger.committed == WORST
    assert events[1]["usage"] is None and events[1]["basis"] == "reserved"
    assert provider.called and provider.last_usage is None


def test_an_interrupted_call_is_logged_and_charged():
    class Interrupted:
        def generate(self, request: GenerationRequest) -> Any:
            raise KeyboardInterrupt

    ledger, events = Ledger(limits()), []
    with pytest.raises(KeyboardInterrupt):
        metered(Interrupted(), ledger, events).generate(REQUEST)
    assert events[1]["status"] == "interrupted"
    assert ledger.committed == WORST


@pytest.mark.parametrize(
    ("kind", "reason", "status", "basis"),
    [
        (ProviderAuthenticationError, "provider_misconfigured", "rejected", "released"),
        (ProviderConfigurationError, "provider_misconfigured", "rejected", "released"),
        (ProviderRequestError, "provider_refused", "rejected", "reserved"),
        (ProviderRateLimitError, "provider_refused", "rejected", "reserved"),
        (ProviderTimeoutError, None, "error", "reserved"),
        (ProviderUnavailableError, None, "error", "reserved"),
        (ProviderResponseError, None, "error", "reserved"),
        (ProviderError, None, "error", "reserved"),
    ],
)
def test_only_a_confirmed_rejection_before_inference_is_free(
    tmp_path: Path, kind: type[Exception], reason: str | None, status: str, basis: str
):
    log = RunLog.create(tmp_path / "run.jsonl", kind="baseline", config=CONFIG)
    ledger = Ledger(limits())
    error = kind("RAW-SENTINEL", provider="mock")
    provider = MeteredProvider(
        MockProvider(error=error, output_schema=True),
        role="judge",
        price=PRICE,
        ledger=ledger,
        record=log.append,
    )
    provider.begin("q-1")
    with pytest.raises(kind):
        provider.generate(REQUEST)
    assert refusal(error) == reason
    event = log.events[-1]
    assert (event["status"], event["basis"]) == (status, basis)
    assert event["error"] == kind.__name__
    assert "RAW-SENTINEL" not in log.path.read_text()
    # Every sent request counts as a call, in this session and in the next.
    for book in (ledger, RunLog.load(log.path).ledger(limits())):
        assert book.calls["judge"] == 1
        assert book.rejected["judge"] == (status == "rejected")
        assert book.committed == (0 if basis == "released" else WORST)
    assert log.uncertain("judge") == (set() if status == "rejected" else {"q-1"})


@pytest.mark.parametrize("limit", [limits(judge=0), limits(WORST - Decimal("1e-9"))])
def test_the_call_is_not_made_when_a_limit_could_be_passed(limit: Limits):
    inner, events = MockProvider(output_schema=True), []
    provider = metered(inner, Ledger(limit), events)
    with pytest.raises(BudgetExceededError):
        provider.generate(REQUEST)
    assert inner.call_count == 0 and events == [] and not provider.called


def test_a_call_exactly_at_the_limit_is_allowed():
    inner = MockProvider(output_schema=True)
    metered(inner, Ledger(limits(WORST)), []).generate(REQUEST)
    assert inner.call_count == 1


@pytest.mark.parametrize("bad", [("NaN", 1), ("Infinity", 1), ("-1", 1), ("1", -1)])
def test_invalid_limits(bad: tuple[str, int]):
    with pytest.raises(ValueError):
        limits(bad[0], bad[1])


# --- run log ---------------------------------------------------------------------

CONFIG = {"dataset": {"sha": "a"}, "judge": {"rubric": "1"}, "simulated": True}


def start(judge: str = "q-1", role: str = "judge") -> dict[str, Any]:
    return {"type": "call_started", "item": judge, "role": role, "reserved_usd": "0.5"}


def test_a_log_is_never_overwritten(tmp_path: Path):
    path = tmp_path / "new" / "run.jsonl"
    RunLog.create(path, kind="baseline", config=CONFIG)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        RunLog.create(path, kind="baseline", config=CONFIG)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"dataset": {"sha": "b"}}, "dataset"),
        ({"judge": {"rubric": "2"}}, "judge"),
        ({"simulated": False}, "simulated"),
        ({"extra": 1}, "extra"),
    ],
)
def test_resume_refuses_a_changed_configuration(
    tmp_path: Path, change: dict[str, Any], named: str
):
    path = tmp_path / "run.jsonl"
    RunLog.create(path, kind="baseline", config=CONFIG)
    with pytest.raises(RunLogError, match=named):
        RunLog.resume(path, kind="baseline", config={**CONFIG, **change})
    with pytest.raises(RunLogError, match="not calibration"):
        RunLog.resume(path, kind="calibration", config=CONFIG)
    assert RunLog.resume(path, kind="baseline", config=CONFIG).config == CONFIG


def test_resumed_ledger_includes_uncertain_calls(tmp_path: Path):
    path = tmp_path / "run.jsonl"
    log = RunLog.create(path, kind="baseline", config=CONFIG)
    log.append(start("q-1"))
    done = {"type": "call_finished", "item": "q-1", "role": "judge", "usage": None}
    log.append({**done, "charged_usd": "0.1", "basis": "reported"})
    log.append(start("q-2"))
    log.append({**done, "item": "q-2", "charged_usd": "0.5", "basis": "reserved"})
    log.append(start("q-3"))  # the process was killed here
    ledger = RunLog.load(path).ledger(limits())
    assert ledger.calls == {"generator": 0, "judge": 3}
    assert ledger.reported["judge"] == Decimal("0.1")
    assert ledger.assumed["judge"] == Decimal("1.0")


def test_a_cut_off_last_line_is_dropped_and_the_log_stays_usable(tmp_path: Path):
    path = tmp_path / "run.jsonl"
    log = RunLog.create(path, kind="baseline", config=CONFIG)
    log.append(start())
    with path.open("a") as file:
        file.write('{"type": "call_fin')
    log = RunLog.load(path)
    assert log.uncertain("judge") == {"q-1"}
    log.append({"type": "stopped", "reason": "x"})
    assert [json.loads(x)["type"] for x in path.read_text().splitlines()] == [
        "header",
        "call_started",
        "stopped",
    ]


@pytest.mark.parametrize("damage", ["", "not json\n", '{"type": "header"}\n'])
def test_damaged_logs_are_refused(tmp_path: Path, damage: str):
    path = tmp_path / "run.jsonl"
    path.write_text(damage)
    with pytest.raises(RunLogError):
        RunLog.load(path)


def test_an_edited_header_is_refused(tmp_path: Path):
    path = tmp_path / "run.jsonl"
    RunLog.create(path, kind="baseline", config=CONFIG)
    path.write_text(path.read_text().replace('"sha": "a"', '"sha": "b"'))
    with pytest.raises(RunLogError):
        RunLog.load(path)


def test_a_call_sent_again_after_a_rejection_can_become_uncertain(tmp_path: Path):
    log = RunLog.create(tmp_path / "run.jsonl", kind="baseline", config=CONFIG)
    log.append(start())
    rejected = {"type": "call_finished", "item": "q-1", "role": "judge", "usage": None}
    rejected |= {"status": "rejected", "charged_usd": "0", "basis": "released"}
    log.append(rejected)
    assert log.uncertain("judge") == set()
    log.append(start())  # sent again; then the process was killed
    assert log.uncertain("judge") == {"q-1"} and log.uncertain("generator") == set()
    ledger = log.ledger(limits())
    assert (ledger.calls["judge"], ledger.rejected["judge"]) == (2, 1)
    assert ledger.committed == Decimal("0.5")


def test_an_older_log_can_be_read_but_not_resumed(tmp_path: Path):
    path = tmp_path / "run.jsonl"
    header = {"type": "header", "format": "aft-040-run/1", "kind": "baseline"}
    header |= {"config": CONFIG, "config_sha256": config_sha256(CONFIG)}
    path.write_text(json.dumps(header) + "\n")
    assert RunLog.load(path).config == CONFIG
    with pytest.raises(RunLogError, match="replayed, not resumed"):
        RunLog.resume(path, kind="baseline", config=CONFIG)
    assert LOG_FORMAT == "aft-040-run/2"
