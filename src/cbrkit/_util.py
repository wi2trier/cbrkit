"""Internal utilities shared by the modules of cbrkit, not part of the public API."""

from collections.abc import Callable, Hashable, Iterable, Sequence
from heapq import nlargest
from operator import itemgetter, lt
from typing import Any

from ._shared.fusion import RRF_K, reciprocal_rank_fusion
from .typing import Casebase, Float, SimMap

type SortKey = tuple[str, Any]


def sort_key(key: Any) -> SortKey:
    """Sort key that orders keys of different types, tuples element by element.

    Keys are grouped by the name of their type and ordered within it by their own order,
    or by their representation if they are not orderable.

    Examples:
        >>> sorted(["10", 2, "2", 10], key=sort_key)
        [2, 10, '10', '2']
    """
    name = type(key).__name__

    if isinstance(key, tuple):
        return name, tuple(map(sort_key, key))

    try:
        _ = lt(key, key)
    except TypeError:
        return name, repr(key)

    return name, key


def sorted_keys[K](keys: Iterable[K]) -> list[K]:
    """Keys in a deterministic order, which for integer and UUIDv7 keys is the order of creation.

    Set iteration order depends on the hash seed of the process,
    so it must never decide between equally good choices.

    Examples:
        >>> sorted_keys([2, "b", 1, "a"])
        [1, 2, 'a', 'b']
        >>> sorted_keys([(1, "a"), (1, 2)])
        [(1, 2), (1, 'a')]
        >>> sorted_keys([2j, 1j, 1 + 0j])
        [(1+0j), 1j, 2j]
    """
    items = list(keys)

    try:
        return sorted(items, key=lambda key: (type(key).__name__, key))
    except TypeError:
        return sorted(items, key=sort_key)


def group_of[V](partition: Callable[[V], Hashable] | None, case: V) -> Hashable:
    """The group of a case by a partition, the same for all cases if there is none."""
    return None if partition is None else partition(case)


def partitions[K, V](
    casebase: Casebase[K, V], partition: Callable[[V], Hashable] | None
) -> dict[Hashable, dict[K, V]]:
    """The cases of a casebase by their partition, all in one if there is none.

    Examples:
        >>> partitions({0: "a", 1: "bb", 2: "c"}, len)
        {1: {0: 'a', 2: 'c'}, 2: {1: 'bb'}}
    """
    groups: dict[Hashable, dict[K, V]] = {}

    for key, case in casebase.items():
        groups.setdefault(group_of(partition, case), {})[key] = case

    return groups


def sim_map2ranking[K, S: Float](
    similarities: SimMap[K, S],
    limit: int | None = None,
    min_similarity: float | None = None,
) -> list[K]:
    """Sort similarity map keys by descending similarity score, ties in map order.

    Args:
        similarities: Similarity by key.
        limit: Maximal number of keys, all if None.
        min_similarity: Minimal similarity of a kept key, any if None.

    Examples:
        >>> sim_map2ranking({"a": 0.5, "b": 0.9, "c": 0.5, "d": 0.1}, 3, 0.2)
        ['b', 'a', 'c']
    """
    scored = [
        (key, float(similarity))
        for key, similarity in similarities.items()
        if min_similarity is None or float(similarity) >= min_similarity
    ]
    ranked = (
        sorted(scored, key=itemgetter(1), reverse=True)
        if limit is None
        else nlargest(limit, scored, key=itemgetter(1))
    )

    return [key for key, _ in ranked]


def identity(value: Any, /) -> Any:
    """Return the argument unchanged, a non-generic identity, since type checkers solve a generic default once for all parameters."""
    return value


def fold[T](value: T, case_sensitive: bool) -> T | str:
    """A value as compared, case-folded if it is a string and the comparison is not case-sensitive."""
    return value.casefold() if isinstance(value, str) and not case_sensitive else value


def first_cases[K, V, S: Float](
    results: Iterable[tuple[Casebase[K, V], SimMap[K, S]]],
) -> dict[K, V]:
    """The case of every scored key, taken from the first result that scored it.

    Examples:
        >>> first_cases([({"a": 1, "b": 2}, {"a": 0.5}), ({"a": 3, "b": 4}, {"a": 0.5, "b": 0.5})])
        {'a': 1, 'b': 4}
    """
    cases: dict[K, V] = {}

    for casebase, similarities in results:
        for key in similarities:
            cases.setdefault(key, casebase[key])

    return cases


def fuse_rankings[K, V, S: Float](
    results: Iterable[tuple[Casebase[K, V], SimMap[K, S]]],
    weights: Sequence[float] | None = None,
    k: int = RRF_K,
    limit: int | None = None,
) -> tuple[dict[K, V], dict[K, float]]:
    """Fuse the rankings of several results by weighted reciprocal rank fusion, see `cbrkit.retrieve.fuse`.

    The case of a key is the one of the first result that scored it, see `first_cases`.
    """
    ranked = list(results)
    scores = reciprocal_rank_fusion(
        (sim_map2ranking(similarities) for _, similarities in ranked), weights, k
    )
    values = first_cases(ranked)
    ranking = sim_map2ranking(scores, limit)

    return {key: values[key] for key in ranking}, {key: scores[key] for key in ranking}
