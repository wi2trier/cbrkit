from collections.abc import Callable, Mapping

__all__ = ["QueryCaseMatrix", "QueryMetricFunc"]

type QueryCaseMatrix[Q, C, V] = Mapping[Q, Mapping[C, V]]
"""A value for every case of every query."""

type QueryMetricFunc = Callable[
    [Mapping[str, int], Mapping[str, float], int | None, int], float | None
]
