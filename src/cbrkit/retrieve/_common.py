"""Shared helpers of the retrievers that score many queries against one casebase at once."""

from collections.abc import Mapping, Sequence
from typing import Any

from .._phase import problems
from ..typing import Batch, problem

__all__ = ["query_groups"]


def query_groups[K](
    batches: Sequence[Batch[K, Any]],
) -> list[tuple[Mapping[K, Any], list[Any]]]:
    """Groups the queries of batches by casebase, so a retriever scores every group in one call.

    The groups hold the problems of the cases and the queries, see `cbrkit.typing.problem`.

    All queries form one group if every batch shares its casebase, otherwise every batch is a group,
    and the flattened results of the groups follow the order of the batches.

    Examples:
        >>> casebase = {"a": 1}
        >>> query_groups([Batch(casebase, 1), Batch(casebase, 2)])
        [({'a': 1}, [1, 2])]
        >>> query_groups([Batch({}, 1), Batch({}, 2)])
        [({}, [1]), ({}, [2])]
    """
    shared = bool(batches) and all(casebase is batches[0][0] for casebase, _ in batches)
    converted = problems(batches[:1] if shared else batches)

    if shared:
        return [(converted[0].casebase, [problem(query) for _, query in batches])]

    return [(casebase, [query]) for casebase, query in converted]
