"""Parallel evaluation of the pairs of a phase in worker threads or on an executor that the caller owns.

The phases of the cycle that compare many pairs of cases and queries, `cbrkit.retrieve.Retriever`, `cbrkit.reuse.Reuser`,
`cbrkit.revise.Reviser`, `cbrkit.retain.Retainer`, and `cbrkit.maintain.Maintainer`, share one `Parallel` configuration.
"""

import itertools
import math
import os
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass

import anyio.to_thread

from .aio import gather, run_sync
from .schema import PythonOnly
from .typing import Batch

__all__ = ["SERIAL", "Parallel"]


@dataclass(slots=True, frozen=True, kw_only=True)
class Parallel:
    """Runs the pairs of a phase in chunks, in parallel in worker threads or on an executor.

    All pairs of all batches are flattened into one list,
    so a function sees as many pairs at once as possible.
    With threads, an executor, or a chunksize, the list is split into chunks that are processed independently.
    To parallelize across batches instead, wrap a retriever with `cbrkit.retrieve.Distribute`.

    Args:
        threads: Runs that many chunks at once in worker threads of anyio, such as on free-threaded Python,
            from which `cbrkit.aio.run_sync` awaits on the event loop of the caller.
            The calling function waits for them in a worker thread of its own, see `cbrkit.aio.to_thread`.
        executor: Runs the chunks, such as a `ProcessPoolExecutor` or an `InterpreterPoolExecutor` that the caller owns,
            in the current thread if None and no threads are given.
        chunksize: Number of pairs per call of the function, all pairs in one call
            without threads or an executor and one chunk per available CPU with them if None.

    Raises:
        ValueError: If both threads and an executor are given.

    Examples:
        >>> Parallel().map(
        ...     [Batch({"a": 1, "b": 2}, 1)],
        ...     lambda pairs: [float(case == query) for case, query in pairs],
        ... )
        [{'a': 1.0, 'b': 0.0}]
    """

    threads: int | None = None
    executor: PythonOnly[Executor | None] = None
    chunksize: PythonOnly[int | None] = None

    def __post_init__(self) -> None:
        if self.threads is not None and self.executor is not None:
            raise ValueError("Give either threads or an executor, not both")

    def map[K, V, R](
        self,
        batches: Sequence[Batch[K, V]],
        func: Callable[[Sequence[tuple[V, V]]], Sequence[R]],
    ) -> list[dict[K, R]]:
        """Applies a function of many pairs to every (case, query) pair and regroups the results per batch."""
        index = [
            (idx, key) for idx, (casebase, _) in enumerate(batches) for key in casebase
        ]
        pairs = [
            (case, query) for casebase, query in batches for case in casebase.values()
        ]

        if self.threads is None and self.executor is None and self.chunksize is None:
            values: Sequence[R] = func(pairs)
        else:
            cpus = os.process_cpu_count() or 1
            size = self.chunksize or max(1, math.ceil(len(pairs) / cpus))
            chunks = list(itertools.batched(pairs, size))
            values = list(itertools.chain.from_iterable(self._run(func, chunks)))

        results: list[dict[K, R]] = [{} for _ in batches]

        for (idx, key), value in zip(index, values, strict=True):
            results[idx][key] = value

        return results

    def _run[V, R](
        self,
        func: Callable[[Sequence[tuple[V, V]]], Sequence[R]],
        chunks: Sequence[Sequence[tuple[V, V]]],
    ) -> Iterable[Sequence[R]]:
        if self.threads is not None:
            return run_sync(self._threads(func, chunks, self.threads))

        if self.executor is None:
            return map(func, chunks)

        futures = [self.executor.submit(func, chunk) for chunk in chunks]

        return (future.result() for future in futures)

    @staticmethod
    async def _threads[V, R](
        func: Callable[[Sequence[tuple[V, V]]], Sequence[R]],
        chunks: Sequence[Sequence[tuple[V, V]]],
        threads: int,
    ) -> list[Sequence[R]]:
        # a limiter of its own, since the caller holds a thread of the shared one while it waits
        limiter = anyio.CapacityLimiter(threads)

        return await gather(
            lambda chunk: anyio.to_thread.run_sync(func, chunk, limiter=limiter),
            chunks,
            limit=threads,
        )


SERIAL = Parallel()
"""Runs everything in the current thread, the default of the functions that take a `Parallel`."""
