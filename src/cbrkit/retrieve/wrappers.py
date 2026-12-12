"""Wrappers that convert, expand, combine, and distribute the batches of functions of the cycle."""

import asyncio
import itertools
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import Any, override

from .._phase import Ranking, gather_all
from .._util import first_cases
from ..aio import gather, run_sync
from ..schema import serializable
from ..sim.aggregator import Aggregator, PositionalAggregation
from ..typing import (
    Batch,
    Casebase,
    CbrFunc,
    ConversionFunc,
    Float,
    Selection,
    SimMap,
    searches_storage,
)
from ._nested import NestedRetriever

__all__ = [
    "Blend",
    "Distribute",
    "Group",
    "GroupCasebase",
    "Transpose",
    "as_groups",
]

type GroupCasebase[K, V] = Casebase[tuple[K, ...], tuple[V, ...]]
"""A casebase whose cases are groups of source cases, keyed by their source keys."""


def as_groups[K, V](casebase: Casebase[K, V]) -> GroupCasebase[K, V]:
    """View a casebase as a casebase of single-case groups.

    Grouped retrieval represents a group of source cases as a single case, which
    lets a retriever score a relation over several cases at once, for instance
    whether a query lies between a pair of cases.
    This function is the entry point into that representation and
    `cbrkit.retrieve.Group` then combines them into wider groups.
    Queries have to be wrapped in a single-case group as well.

    Args:
        casebase: Source casebase to view as groups.

    Returns:
        A casebase mapping each source key to a group holding only that case.

    Examples:
        >>> as_groups({"a": 1, "b": 2})
        {('a',): (1,), ('b',): (2,)}
    """
    return {(key,): (case,) for key, case in casebase.items()}


def _per_casebase[C, R](casebases: Sequence[C], func: Callable[[C], R]) -> list[R]:
    """Applies a function once per distinct casebase object, since queries commonly share one."""
    results: dict[int, R] = {}

    for casebase in casebases:
        if id(casebase) not in results:
            results[id(casebase)] = func(casebase)

    return [results[id(casebase)] for casebase in casebases]


@dataclass(slots=True, frozen=True, kw_only=True)
class Transpose[K, V1, V2, S: Float](CbrFunc[K, V1, S]):
    """Transforms a retriever function from one type to another.

    Useful when the input values need to be converted before retrieval,
    for instance, when the cases are nested and you only need to compare a subset of the values.
    The retriever has to score the converted cases it is given,
    so a retriever that searches its own storage cannot be transposed.

    Args:
        retriever: The retriever function to be used on the converted values.
        conversion: A function that converts the input values from one type to another.

    Examples:
        >>> from cbrkit.cycle import run_query_sync
        >>> from cbrkit.retrieve import Retriever
        >>> from cbrkit.sim.generic import Equality
        >>> retriever = Transpose(retriever=Retriever(measure=Equality()), conversion=str.lower)
        >>> run_query_sync({"a": "X", "b": "y"}, "x", retriever).similarities
        {'a': 1.0, 'b': 0.0}
    """

    retriever: CbrFunc[K, V2, S]
    conversion: ConversionFunc[V1, V2]

    @override
    async def __call__(
        self, batches: Sequence[Batch[K, V1]], /
    ) -> Sequence[Selection[K, V1, S]]:
        casebases = _per_casebase(
            [casebase for casebase, _ in batches],
            lambda casebase: {
                key: self.conversion(value) for key, value in casebase.items()
            },
        )
        inner_results = await self.retriever(
            [
                Batch(casebase, self.conversion(query))
                for casebase, (_, query) in zip(casebases, batches, strict=True)
            ]
        )

        return [
            Selection(original_casebase, result.similarities)
            for (original_casebase, _), result in zip(
                batches, inner_results, strict=True
            )
        ]


def _combine_groups[K, V](
    casebase: GroupCasebase[K, V],
    size: int,
    ordered: bool,
    filter: Callable[[tuple[V, ...]], bool] | None,
) -> dict[tuple[K, ...], tuple[V, ...]]:
    """Concatenate the groups of a grouped casebase into wider groups."""
    if size < 1:
        raise ValueError("size must be at least 1")

    combinator = itertools.permutations if ordered else itertools.combinations
    combined: dict[tuple[K, ...], tuple[V, ...]] = {}

    for group in combinator(casebase.items(), size):
        key_group: tuple[K, ...] = ()
        case_group: tuple[V, ...] = ()

        for key, case in group:
            key_group += key
            case_group += case

        if filter is None or filter(case_group):
            combined[key_group] = case_group

    return combined


@dataclass(slots=True, frozen=True, kw_only=True)
class Group[K, V, S: Float](CbrFunc[tuple[K, ...], tuple[V, ...], S]):
    """Combines the cases of a grouped casebase into wider groups before retrieval.

    Takes the casebase produced by `cbrkit.retrieve.as_groups` and enumerates
    every group of `size` cases, which the wrapped retriever then scores against
    the query.
    Because its input and output casebases have the same type, it composes
    inside a retriever chain, so a cheap retriever can narrow down the source
    cases before this combinatorial expansion happens.
    The expansion is materialized per query, producing `n choose size`
    groups, or `n! / (n - size)!` when ordered.

    Args:
        retriever: The retriever function applied to the combined groups.
        size: Number of cases combined into each group.
        ordered: Whether different orders of the same cases produce separate
            groups, i.e. permutations instead of combinations.
        filter: Optional predicate that decides whether a group is kept.
            Groups are discarded as they are created, so a selective predicate
            also bounds the memory needed to hold the expansion.

    Examples:
        >>> import cbrkit
        >>> casebase = cbrkit.retrieve.as_groups({"a": 0.0, "b": 10.0})
        >>> def between(case, query):
        ...     return float(min(case) <= query[0] <= max(case))
        >>> retriever = Group(retriever=cbrkit.retrieve.Retriever(measure=between), size=2)
        >>> result = cbrkit.cycle.run_query_sync(casebase, (4.0,), retriever)
        >>> result.ranking
        (('a', 'b'),)
    """

    # the keys are left open, since the retrievers are generic in them
    retriever: CbrFunc[Any, tuple[V, ...], S]
    size: int = 2
    ordered: bool = False
    filter: Callable[[tuple[V, ...]], bool] | None = None

    @override
    async def __call__(
        self, batches: Sequence[Batch[tuple[K, ...], tuple[V, ...]]], /
    ) -> Sequence[Selection[tuple[K, ...], tuple[V, ...], S]]:
        expanded = _per_casebase(
            [casebase for casebase, _ in batches],
            lambda casebase: _combine_groups(
                casebase, self.size, self.ordered, self.filter
            ),
        )

        return await self.retriever(
            [
                Batch(casebase, query)
                for casebase, (_, query) in zip(expanded, batches, strict=True)
            ]
        )


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Blend[K, V, S: Float](Ranking, CbrFunc[K, V, float]):
    """Combines multiple retriever functions into one by aggregating their similarities.

    To merge rankings rather than similarities, use `Fuse`.
    The retrievers run concurrently, and the combined cases are those that the retrievers return,
    so retrievers that search their own storages can be combined.
    If multiple retrievers return different values for the same key,
    the value of the first retriever in order wins, like in `Fuse`.

    Args:
        retrievers: The retriever functions to be combined.
        aggregator: Aggregates the similarities of a case from the retrievers,
            weighted by the positions of the retrievers, any `cbrkit.typing.AggregatorFunc` in Python.
        default: Similarity of a case that a retriever did not return,
            only cases that every retriever returns are kept if None.

    Examples:
        >>> from cbrkit.cycle import run_query_sync
        >>> from cbrkit.retrieve import Retriever
        >>> first = Retriever(measure=lambda case, query: 1.0, min_similarity=1.0)
        >>> second = Retriever(measure=lambda case, query: float(case == query), min_similarity=1.0)
        >>> run_query_sync({"a": 1, "b": 2}, 1, Blend(retrievers=[first, second])).similarities
        {'a': 1.0, 'b': 0.5}
        >>> run_query_sync({"a": 1, "b": 2}, 1, Blend(retrievers=[first, second], default=None)).similarities
        {'a': 1.0}
    """

    retrievers: Sequence[NestedRetriever[K, V, S]]
    aggregator: PositionalAggregation = field(default_factory=Aggregator[int])
    default: float | None = 0.0

    @property
    def searches_storage(self) -> bool:
        """Whether all the retrievers search their own storage."""
        return all(map(searches_storage, self.retrievers))

    @override
    async def __call__(
        self, batches: Sequence[Batch[K, V]], /
    ) -> Sequence[Selection[K, V]]:
        results: list[tuple[Casebase[K, V], SimMap[K, float]]] = []

        for rankings in await gather_all(self.retrievers, batches):
            sim_maps = [ranking.similarities for ranking in rankings]
            keys = list(dict.fromkeys(key for sim_map in sim_maps for key in sim_map))

            if self.default is None:
                keys = [key for key in keys if all(key in m for m in sim_maps)]

            combined: dict[K, float] = {}

            for key in keys:
                sims: list[S | float] = [
                    sim_map.get(key, self.default or 0.0) for sim_map in sim_maps
                ]
                combined[key] = self.aggregator(sims)

            cases = first_cases(
                (ranking.casebase, ranking.similarities) for ranking in rankings
            )
            results.append(({key: cases[key] for key in combined}, combined))

        return self.select(results)


def _run[K, V, S: Float](
    retriever: CbrFunc[K, V, S], batches: Sequence[Batch[K, V]]
) -> Sequence[Selection[K, V, S]]:
    """Runs a retriever in a worker of an executor, which awaits it on an event loop of its own."""
    return run_sync(retriever(batches))


@dataclass(slots=True, frozen=True, kw_only=True)
class Distribute[K, V, S: Float](CbrFunc[K, V, S]):
    """Wrapper that parallelizes retrieval across batches.

    While `Retriever` flattens all batches into a single list of pairwise
    comparisons and parallelizes individual similarity computations,
    `Distribute` calls the wrapped retriever separately for each
    (casebase, query) pair and runs those calls concurrently.

    Use this when you have many independent queries and want to process
    them in parallel as separate retrieval tasks.

    Args:
        retriever: The retriever function to be used, typically a `Retriever`.
        executor: Runs the calls in parallel on an executor that the caller owns, such as a `ProcessPoolExecutor`,
            which needs a picklable retriever and awaits it on an event loop of its own.
            The calls are awaited concurrently on the event loop of the caller if None.
        concurrency: Most calls at once, the others wait for one.
    """

    retriever: CbrFunc[K, V, S]
    executor: Executor | None = None
    concurrency: int = 32

    @property
    def searches_storage(self) -> bool:
        """Whether the wrapped retriever searches its own storage."""
        return searches_storage(self.retriever)

    @override
    async def __call__(
        self, batches: Sequence[Batch[K, V]], /
    ) -> Sequence[Selection[K, V, S]]:
        executor = self.executor

        if executor is None:
            results = await gather(
                lambda batch: self.retriever([batch]),
                batches,
                limit=self.concurrency,
            )
        else:
            loop = asyncio.get_running_loop()
            results = await gather(
                lambda batch: loop.run_in_executor(
                    executor, _run, self.retriever, [batch]
                ),
                batches,
                limit=self.concurrency,
            )

        return [selection for (selection,) in results]
