"""Shared scoring, adaptation, selection, and calls of the retrieval, reuse, revise, and retain functions."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

from ._util import sim_map2ranking
from .aio import gather
from .typing import (
    Batch,
    Case,
    Casebase,
    CbrFunc,
    Float,
    Selection,
    Sim,
    SimMap,
    problem,
)


def problems[K](batches: Sequence[Batch[K, Any]]) -> list[Batch[K, Any]]:
    """The batches with the problems of their cases and queries, see `cbrkit.typing.problem`."""
    return [
        Batch({key: problem(case) for key, case in casebase.items()}, problem(query))
        for casebase, query in batches
    ]


def reused[V](case: V, query: V, adapted: V) -> tuple[V, Any]:
    """The case that reuses an adapted case for a query and the problem that is scored against the query.

    A split case solves the problem of the query with the adapted solution and is scored by its source problem,
    since its new problem is the one of the query,
    while an unsplit case is its own problem and solution.
    """
    if isinstance(case, Case) and isinstance(query, Case) and isinstance(adapted, Case):
        return replace(adapted, problem=query.problem), case.problem

    return adapted, adapted


def normalize[K, S: Float](similarities: SimMap[K, S]) -> dict[K, S]:
    """Scale the similarities min-max to between 0 and 1, keeping the details of every `cbrkit.typing.Sim`.

    When all similarities coincide, such as for a single case, they keep their values clipped to between 0 and 1,
    since the range gives no scale to rescale them by.

    Examples:
        >>> normalize({"a": 2.0, "b": 4.0, "c": 3.0})
        {'a': 0.0, 'b': 1.0, 'c': 0.5}
        >>> normalize({"a": Sim(value=0.4)})
        {'a': Sim(value=0.4)}
        >>> normalize({"a": 7.0, "b": 7.0}), normalize({"a": -1.0})
        ({'a': 1.0, 'b': 1.0}, {'a': 0.0})
    """
    values = [float(similarity) for similarity in similarities.values()]
    low, high = (min(values), max(values)) if values else (0.0, 0.0)

    return {
        key: _rescaled(
            similarity,
            min(max(value, 0.0), 1.0) if low == high else (value - low) / (high - low),
        )
        for (key, similarity), value in zip(similarities.items(), values, strict=True)
    }


def _rescaled[S: Float](similarity: S, value: float) -> S:
    """The similarity with another value, keeping its type and details."""
    if isinstance(similarity, Sim):
        return replace(similarity, value=value)

    # a plain number, whose widest type is float
    return cast(S, value)


@dataclass(slots=True, frozen=True, kw_only=True)
class Ranking:
    """Selection of the best cases, the fields that every ranking function of the cycle shares.

    Retrievers, storage retrievers, rerankers, reusers, and revisers inherit it,
    implement `cbrkit.typing.CbrFunc` themselves, and pass their scored cases to `select`.

    Args:
        limit: Maximal number of kept cases per query, all if None.
        min_similarity: Minimal (normalized) similarity of a kept case, any if None.
        normalize_scores: Scale the similarities of every query min-max to between 0 and 1 before the selection,
            clipped to between 0 and 1 if they coincide, keeping the details of every `cbrkit.typing.Sim`.
    """

    limit: int | None = None
    min_similarity: float | None = None
    normalize_scores: bool = False

    def select[K, W, T: Float](
        self, results: Iterable[tuple[Casebase[K, W], SimMap[K, T]]]
    ) -> list[Selection[K, W, T]]:
        """Keep the best cases of every result, normalized first if `normalize_scores` is set.

        Args:
            results: Cases with their similarities, one pair per batch.

        Examples:
            >>> Ranking(limit=1).select([({"a": 1, "b": 2}, {"a": 0.2, "b": 0.8})])
            [Selection(casebase={'a': 1, 'b': 2}, similarities={'b': 0.8})]
        """
        selected: list[Selection[K, W, T]] = []

        for casebase, similarities in results:
            if self.normalize_scores:
                similarities = normalize(similarities)

            if self.limit is not None or self.min_similarity is not None:
                ranking = sim_map2ranking(similarities, self.limit, self.min_similarity)
                similarities = {key: similarities[key] for key in ranking}

            selected.append(Selection(casebase, similarities))

        return selected

    def select_scores[K, W, T: Float](
        self, batches: Sequence[Batch[K, W]], scores: Iterable[SimMap[K, T]]
    ) -> list[Selection[K, W, T]]:
        """Keep the best cases of every batch by their scores, given in the order of the batches, see `select`."""
        return self.select(
            zip((casebase for casebase, _ in batches), scores, strict=True)
        )


async def gather_all[K, V, S: Float](
    funcs: Iterable[CbrFunc[K, V, S]], batches: Sequence[Batch[K, V]]
) -> list[list[Selection[K, V, S]]]:
    """Run functions of the cycle concurrently, giving the selections of all of them for every batch."""
    results = await gather(lambda func: func(batches), funcs)

    if any(len(result) != len(batches) for result in results):
        raise ValueError("Expected one selection per batch")

    return [[result[idx] for result in results] for idx in range(len(batches))]
