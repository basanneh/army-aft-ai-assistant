"""AFT-040: the baseline command over real retrieval, with simulated providers.

Opt-in: ``AFT_DB_TESTS=1`` and ``AFT_EMBEDDING_MODELS=1``. Uses the stored r07
collection and the cached BGE model, read-only. No paid API call. Reports go to
a temporary folder.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_rag_service_real import chunk_set_id  # noqa: F401  (fixture)
from test_vector_ingestion_real_model import GOLDEN_SPACE

from backend.evaluation import rag_baseline as cli
from backend.evaluation.rag_runner import BaselineRunner

pytestmark = pytest.mark.integration


@pytest.fixture
def settings(chunk_set_id: int, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setenv("AFT_CHUNK_SET_ID", str(chunk_set_id))
    monkeypatch.setenv("AFT_EMBEDDING_FINGERPRINT", GOLDEN_SPACE)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for name in ("AFT_TOP_K", "AFT_MAX_CONTEXT_CHARS", "AFT_MAX_OUTPUT_TOKENS"):
        monkeypatch.delenv(name, raising=False)


def run(out: Path, *extra: str) -> int:
    return cli.main(["run", "--provider", "mock", "--out", str(out), *extra])


def report(out: Path, n: int) -> dict:
    (path,) = out.glob(f"*-report-{n}.json")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.usefixtures("settings")
def test_pilot_then_complete_run(tmp_path: Path) -> None:
    assert run(tmp_path, "--max-questions", "3") == 3
    (log,) = tmp_path.glob("*.jsonl")
    pilot = report(tmp_path, 1)
    assert pilot["aggregate"]["counts"]["attempted"] == 3
    assert pilot["run"]["simulated"] and not pilot["run"]["complete"]

    assert run(tmp_path, "--resume", str(log)) == 0
    full = report(tmp_path, 2)
    assert full["run"]["complete"]
    assert full["costs"]["calls"] == {"generator": 30, "judge": 30}
    assert full["aggregate"]["counts"]["judged"] == 30
    assert full["configuration"]["dataset"]["split"] == "development"
    # The values of the frozen AFT-015 development baseline configuration.
    evidence = full["aggregate"]["evidence"]
    for stage in ("retrieval", "retained"):
        assert evidence[stage]["evidence_complete"]["numerator"] == 25
        assert evidence[stage]["evidence_complete"]["denominator"] == 30


@pytest.mark.usefixtures("settings")
def test_wrong_collection_or_space_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("AFT_CHUNK_SET_ID", "999999")
    assert run(tmp_path) == 1
    assert "AFT_CHUNK_SET_ID is not the dataset's baseline" in caplog.text
    monkeypatch.setenv("AFT_EMBEDDING_FINGERPRINT", "0" * 64)
    assert run(tmp_path) == 1
    assert "AFT_EMBEDDING_FINGERPRINT is not the loaded" in caplog.text
    assert list(tmp_path.iterdir()) == []


@pytest.mark.usefixtures("settings")
def test_an_unexpected_error_still_leaves_a_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(self: BaselineRunner, **kwargs: object) -> None:
        raise ZeroDivisionError

    monkeypatch.setattr(BaselineRunner, "run", broken)
    with pytest.raises(ZeroDivisionError):
        run(tmp_path)
    assert report(tmp_path, 1)["aggregate"]["counts"]["attempted"] == 0
