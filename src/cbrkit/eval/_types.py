from collections.abc import Callable, Mapping
from typing import Literal

__all__ = ["QueryCaseMatrix", "QueryMetricFunc", "RoundMode"]

type RoundMode = Literal["floor", "ceil", "nearest"]
"""How scaled similarity scores become integer relevance judgments."""

type QueryCaseMatrix[Q, C, V] = Mapping[Q, Mapping[C, V]]
"""A value for every case of every query."""

type QueryMetricFunc = Callable[
    [Mapping[str, int], Mapping[str, float], int | None, int], float | None
]
