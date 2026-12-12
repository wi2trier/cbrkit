"""Reciprocal rank fusion, which merges rankings whose scores are not comparable by the ranks of their keys."""

from collections.abc import Iterable, Sequence

__all__ = ["RRF_K", "reciprocal_rank_fusion"]

RRF_K = 60
"""Smoothing constant of reciprocal rank fusion, larger values narrow the gap between top ranks."""


def reciprocal_rank_fusion[K](
    rankings: Iterable[Iterable[K]],
    /,
    weights: Sequence[float] | None = None,
    k: int = RRF_K,
) -> dict[K, float]:
    """Scores the keys of rankings by weighted reciprocal rank fusion, the sum of `weight / (k + rank)` over the rankings.

    Args:
        rankings: The keys of every ranking, best first.
        weights: Weight of every ranking, 1 for each if None.
        k: Smoothing constant, larger values narrow the gap between top ranks.

    Returns:
        The score of every key, in the order the keys are first seen.

    Examples:
        >>> reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=0)
        {'a': 1.0, 'b': 1.5, 'c': 0.5}
    """
    scores: dict[K, float] = {}
    weighted = (
        zip(rankings, weights, strict=True)
        if weights is not None
        else ((ranking, 1.0) for ranking in rankings)
    )

    for ranking, weight in weighted:
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)

    return scores
