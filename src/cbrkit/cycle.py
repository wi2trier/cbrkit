"""Runs the functions of the CBR cycle on queries, one function after another.

Retrievers, reusers, and revisers share one protocol, `cbrkit.typing.CbrFunc`:
an asynchronous function takes a `cbrkit.typing.Batch` of a casebase and a query per query
and returns the `cbrkit.typing.Selection` of the cases it keeps with their scores,
so any of them can follow any other, for instance a reranker after a retriever
or a reviser after a reuser.
Each function works on the cases its predecessor kept.
`run` records one step per function, while `run_query` keeps only the last result and skips the metadata.
A `cbrkit.retain.Retainer` closes the cycle by storing the cases that reach it,
but it only plans changes of a storage and is no step, see `cbrkit.system.System.cycle`,
and neither is the maintenance of the whole case base, see `cbrkit.maintain`.
Cases and queries are of the same type, split into problem and solution if they are `cbrkit.typing.Case`s.

`run` and `run_query` await the functions one after another,
and the pure ones, such as `cbrkit.retrieve.Retriever`, compute in a worker thread,
from which measures that embed or generate await their models on the event loop of the run.
`run_query` runs one query, and `run_sync` and `run_query_sync` are `cbrkit.aio.run_sync` around them for synchronous code.

The source of the cases (`cbrkit.typing.CaseSource`) is a casebase, a storage (`cbrkit.typing.Index`) whose current cases are read once per run,
or None if the first function searches its own storage, such as a retriever of `cbrkit.indexable`.
The casebase of the first function is then the sentinel `cbrkit.typing.Unbounded`, while any empty casebase holds no cases.

Example:
    >>> from cbrkit.retrieve import Retriever
    >>> from cbrkit.sim.generic import Equality
    >>> result = run_query_sync(
    ...     {"a": "x", "b": "y", "c": "x"},
    ...     "x",
    ...     Retriever(measure=Equality(), min_similarity=0.5),
    ... )
    >>> result.ranking
    ('a', 'c')
    >>> [hit.key for hit in result.hits(limit=1)]
    ['a']
"""

import logging
from collections.abc import Mapping, Sequence
from timeit import default_timer

from .aio import run_sync as _run_sync
from .model import QueryResult, Result, Step
from .schema import get_metadata, get_name
from .typing import Batch, Casebase, CaseSource, CbrFunc, Float, Unbounded

__all__ = [
    "run",
    "run_query",
    "run_query_sync",
    "run_sync",
]

logger = logging.getLogger(__name__)

type _History[Q, T] = tuple[Sequence[Q], list[Step[Q, T]]]


async def _prepare[K, V, S: Float](
    source: CaseSource[K, V], funcs: Sequence[CbrFunc[K, V, S]]
) -> Casebase[K, V]:
    if not funcs:
        raise ValueError("At least one function is required")

    for func in funcs:
        if not callable(func):
            raise TypeError(f"{get_name(func)} is not a function of the cycle")

    if source is None:
        return Unbounded()

    if isinstance(source, Mapping):
        return source

    return await source.get_index()


async def run[Q, K, V, S: Float](
    source: CaseSource[K, V],
    queries: Mapping[Q, V],
    *funcs: CbrFunc[K, V, S],
) -> Result[Q, K, V, S]:
    """Runs the functions on several queries against the same cases.

    Args:
        source: The cases, a storage whose current cases are read once,
            or None if the first function searches its own storage.
        queries: The queries by their keys.
        funcs: The functions of the cycle in the order in which they run.

    Raises:
        ValueError: If no function is given.
        TypeError: If a function is not callable, such as a `cbrkit.retain.Retainer`.
    """
    casebase = await _prepare(source, funcs)
    keys: list[Q] = []
    batches: list[Batch[K, V]] = []

    for key, query in queries.items():
        keys.append(key)
        batches.append(Batch(casebase, query))

    steps: list[Step[Q, QueryResult[K, V, S]]] = []
    start = default_timer()
    await _run(batches, funcs, (keys, steps))

    return Result(steps=tuple(steps), duration=default_timer() - start)


async def _run[Q, K, V, S: Float](
    batches: list[Batch[K, V]],
    funcs: Sequence[CbrFunc[K, V, S]],
    history: _History[Q, QueryResult[K, V, S]] | None = None,
) -> list[QueryResult[K, V, S]]:
    """Runs the phases, recording their results and metadata only when requested."""
    results: list[QueryResult[K, V, S]] = []
    count = len(funcs)

    for i, func in enumerate(funcs, start=1):
        if logger.isEnabledFor(logging.INFO):
            logger.info("Running %s (%d/%d)", get_name(func), i, count)

        step_start = default_timer() if history is not None else 0
        outputs = await func(batches)
        results = [
            QueryResult(
                query=query,
                # cases without a score are dropped, so filtering functions shrink the casebase
                casebase={case_key: cases[case_key] for case_key in similarities},
                similarities=similarities,
            )
            for (_, query), (cases, similarities) in zip(batches, outputs, strict=True)
        ]

        if history is not None:
            keys, steps = history
            steps.append(
                Step(
                    outputs=dict(zip(keys, results, strict=True)),
                    metadata=get_metadata(func),
                    duration=default_timer() - step_start,
                )
            )

        if i < count:
            batches = [Batch(entry.casebase, entry.query) for entry in results]

    return results


def run_sync[Q, K, V, S: Float](
    source: CaseSource[K, V],
    queries: Mapping[Q, V],
    *funcs: CbrFunc[K, V, S],
) -> Result[Q, K, V, S]:
    """Runs the functions on several queries synchronously, `cbrkit.aio.run_sync` around `run`.

    Raises:
        RuntimeError: If an event loop runs in the current thread, await `run` there.

    Examples:
        >>> import cbrkit
        >>> import polars as pl
        >>> casebase = cbrkit.io.Polars(pl.read_csv("./data/cars-1k.csv"))
        >>> retriever = cbrkit.retrieve.Retriever(
        ...     measure=cbrkit.sim.AttributeValue(
        ...         attributes={
        ...             "price": cbrkit.sim.numbers.Linear(max_distance=100000),
        ...             "year": cbrkit.sim.numbers.Linear(max_distance=50),
        ...         },
        ...     ),
        ...     limit=3,
        ... )
        >>> result = run_sync(casebase, {"a": casebase[42], "b": casebase[7]}, retriever)
        >>> result["a"].ranking[0], len(result), len(result.steps)
        (42, 2, 1)
    """
    return _run_sync(run(source, queries, *funcs))


async def run_query[K, V, S: Float](
    source: CaseSource[K, V],
    query: V,
    *funcs: CbrFunc[K, V, S],
) -> QueryResult[K, V, S]:
    """Runs the functions on one query and returns the result of the last one.

    Use `run` to keep the results of the intermediate functions.

    Args:
        source: The cases, a storage whose current cases are read once,
            or None if the first function searches its own storage.
        query: The query.
        funcs: The functions of the cycle in the order in which they run.

    Raises:
        ValueError: If no function is given.
    """
    casebase = await _prepare(source, funcs)
    [result] = await _run([Batch(casebase, query)], funcs)

    return result


def run_query_sync[K, V, S: Float](
    source: CaseSource[K, V],
    query: V,
    *funcs: CbrFunc[K, V, S],
) -> QueryResult[K, V, S]:
    """Runs the functions on one query synchronously, `cbrkit.aio.run_sync` around `run_query`.

    Raises:
        RuntimeError: If an event loop runs in the current thread, await `run_query` there.

    Examples:
        >>> from cbrkit.indexable import InMemory
        >>> from cbrkit.retrieve import Retriever
        >>> from cbrkit.sim.generic import Equality
        >>> run_query_sync(InMemory({0: "a", 1: "b"}, key_type=int), "a", Retriever(measure=Equality())).similarities
        {0: 1.0, 1: 0.0}
        >>> run_query_sync({}, "a", Retriever(measure=Equality())).similarities
        {}
    """
    return _run_sync(run_query(source, query, *funcs))
