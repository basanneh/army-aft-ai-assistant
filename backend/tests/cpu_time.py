"""How the timing tests measure CPU time (AFT-026).

``fastest`` compares two input sizes: is an algorithm linear? CPU time leaves out
waiting for a busy computer, but the processor itself also runs slower when its cores
are shared. That can only add time, so the fastest of several runs is closest to the
real cost. Every run always happens: this is not a retry after a failure, and a
quadratic algorithm is about 16 times slower in every run.

Python's garbage collector is paused during these runs. A full collection checks every
live object of the test process, also those of earlier tests. A small run could avoid
it and a large one could not, which made linear algorithms look worse than linear.

``fastest_normal`` is for absolute limits. The collector runs as in normal execution.
"""

import gc
import time
from collections.abc import Callable

REPEATS = 3


def cpu_seconds(work: Callable[[], object]) -> float:
    started = time.process_time()
    work()
    return time.process_time() - started


def cpu_seconds_without_collector(work: Callable[[], object]) -> float:
    """The collector's own state is restored, also after an error."""
    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        return cpu_seconds(work)
    finally:
        if was_enabled:
            gc.enable()
        else:
            gc.disable()


def fastest(
    small: Callable[[], object], large: Callable[[], object]
) -> tuple[float, float]:
    """The lowest CPU time of each, measured in turns, only for their ratio."""
    runs = [
        (cpu_seconds_without_collector(small), cpu_seconds_without_collector(large))
        for _ in range(REPEATS)
    ]
    return min(run[0] for run in runs), min(run[1] for run in runs)


def fastest_normal(work: Callable[[], object]) -> float:
    """The lowest CPU time in normal execution, for an absolute limit."""
    return min(cpu_seconds(work) for _ in range(REPEATS))
