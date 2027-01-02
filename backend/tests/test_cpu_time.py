"""The helper of the timing tests must not change the garbage collector (AFT-026)."""

import gc
from collections.abc import Callable, Iterator

import pytest
from cpu_time import REPEATS, cpu_seconds_without_collector, fastest, fastest_normal


@pytest.fixture(autouse=True)
def collector() -> Iterator[None]:
    was_enabled = gc.isenabled()
    yield
    (gc.enable if was_enabled else gc.disable)()


def _fail() -> None:
    raise ValueError("synthetic")


@pytest.mark.parametrize("switch", [gc.enable, gc.disable])
@pytest.mark.parametrize("work", [gc.isenabled, gc.enable, gc.disable])
def test_state_is_restored(
    switch: Callable[[], None], work: Callable[[], object]
) -> None:
    switch()
    before = gc.isenabled()
    cpu_seconds_without_collector(work)
    assert gc.isenabled() is before


@pytest.mark.parametrize("switch", [gc.enable, gc.disable])
def test_state_is_restored_after_an_error(switch: Callable[[], None]) -> None:
    switch()
    before = gc.isenabled()
    with pytest.raises(ValueError, match="synthetic"):
        cpu_seconds_without_collector(_fail)
    assert gc.isenabled() is before


def test_collection_happens_before_each_run_and_never_during_it() -> None:
    gc.enable()
    events: list[str] = []

    def log(phase: str, info: dict[str, int]) -> None:
        if phase == "start" and info["generation"] == 2:
            events.append("collection")

    def work() -> None:
        assert not gc.isenabled()
        events.append("work")

    gc.callbacks.append(log)
    try:
        fastest(work, work)
    finally:
        gc.callbacks.remove(log)
    assert events == ["collection", "work"] * 2 * REPEATS


def test_absolute_limits_are_measured_with_the_collector() -> None:
    gc.enable()
    states: list[bool] = []
    fastest_normal(lambda: states.append(gc.isenabled()))
    assert states == [True] * REPEATS
