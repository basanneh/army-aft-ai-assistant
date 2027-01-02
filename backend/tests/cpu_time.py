"""How the timing tests compare two input sizes (AFT-026).

They check that an algorithm is linear, not how long a user waits. CPU time leaves
out waiting for a busy computer, but the processor itself also runs slower when its
cores are shared. That can only add time, so the fastest of several runs is closest
to the real cost. Every run always happens: this is not a retry after a failure, and
a quadratic algorithm is about 16 times slower in every run.
"""

import time
from collections.abc import Callable

REPEATS = 3


def cpu_seconds(work: Callable[[], object]) -> float:
    started = time.process_time()
    work()
    return time.process_time() - started


def fastest(
    small: Callable[[], object], large: Callable[[], object]
) -> tuple[float, float]:
    """The lowest CPU time of each, measured in turns."""
    runs = [(cpu_seconds(small), cpu_seconds(large)) for _ in range(REPEATS)]
    return min(run[0] for run in runs), min(run[1] for run in runs)
